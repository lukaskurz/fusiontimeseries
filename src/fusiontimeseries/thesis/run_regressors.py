"""Experiment thesis_v7_regressors: ridge / GP / boosting on cheap linear features vs kNN.

    uv run --no-sync python -m fusiontimeseries.thesis.run_regressors
"""

from __future__ import annotations

import json
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.thesis.data import DATA_DIR, Simulation, load_simulations
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_h1_retrieval import is_sibling
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v7_regressors"
PARAMS = {
    "adiabatic": ["q", "shat", "rlt_i", "rln"],
    "kinetic": ["q", "shat", "rlt_i", "rln", "rlt_e", "te_ti", "eps", "beta", "collisionality"],
}
K = 5
SEED = 0


def lin_block(s: Simulation, ky_grid: np.ndarray) -> np.ndarray:
    """γ(k_y) and log W(k_y) on a common k_y grid, plus log Q_QL."""
    ky = s.lin_ky
    g = np.interp(ky_grid, ky, np.nan_to_num(s.lin_gamma, nan=0.0))
    w = np.interp(ky_grid, ky, np.log(np.clip(np.nan_to_num(s.lin_weight, nan=0.0), 1e-6, None)))
    return np.concatenate([g, w, [np.log(max(q_ql_raw(s), 1e-6))]])


def features(sims: list[Simulation], kind: str) -> dict[str, np.ndarray]:
    ky_grid = np.linspace(0, max(float(np.nanmax(s.lin_ky)) for s in sims), 32)
    p = np.array([[s.params.get(c, 0.0) for c in PARAMS[kind]] for s in sims])
    lin = np.stack([lin_block(s, ky_grid) for s in sims])
    gamma = lin[:, :32]
    return {"params": p, "lin": lin, "params+lin": np.hstack([p, lin]), "_gamma": gamma}


def models() -> dict:
    cv = KFold(5, shuffle=True, random_state=SEED)
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "gp": make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                ConstantKernel() * RBF(length_scale=3.0, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(),
                normalize_y=True,
                n_restarts_optimizer=3,
                random_state=SEED,
            ),
        ),
        "boost": GridSearchCV(
            HistGradientBoostingRegressor(random_state=SEED),
            {"learning_rate": [0.03, 0.1], "max_depth": [3, None], "min_samples_leaf": [5, 20]},
            cv=cv,
            scoring="neg_root_mean_squared_error",
        ),
    }


def knn(Xtr, ytr, Xq, sims_tr, sims_q, k=K):
    """kNN mean with sibling exclusion; X already standardized."""
    out = []
    for x, sq in zip(Xq, sims_q):
        d = np.linalg.norm(Xtr - x, axis=1)
        d[[is_sibling(st, sq) for st in sims_tr]] = np.inf
        out.append(float(ytr[np.argsort(d, kind="stable")[:k]].mean()))
    return np.array(out)


def run_kind(kind: str) -> tuple[dict, pd.DataFrame]:
    sims = load_simulations(kind, with_trace_only=False)
    sims = [s for s in sims if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
    F = features(sims, kind)
    y = np.array([s.qbar for s in sims])
    sp = np.array([s.split for s in sims])
    tr, te = sp == "train", sp != "train"
    sims_tr = [s for s, m in zip(sims, tr) if m]
    sims_te = [s for s, m in zip(sims, te) if m]
    pred = pd.DataFrame({"name": [s.name for s in sims_te], "split": sp[te], "qbar": y[te]})

    raw = np.array([q_ql_raw(s) for s in sims])
    pred["ql"] = fit_scale(raw[tr], y[tr]) * raw[te]
    g = StandardScaler().fit(F["_gamma"][tr])
    pred["knn_gamma"] = knn(g.transform(F["_gamma"][tr]), y[tr], g.transform(F["_gamma"][te]), sims_tr, sims_te)
    # gamma + params with the thesis_v6 block weights (0.5 / dim, 1.0 / dim)
    pz = StandardScaler().fit(F["params"][tr])
    comb_tr = np.hstack([g.transform(F["_gamma"][tr]) * np.sqrt(0.5 / 32), pz.transform(F["params"][tr]) * np.sqrt(1 / F["params"].shape[1])])
    comb_te = np.hstack([g.transform(F["_gamma"][te]) * np.sqrt(0.5 / 32), pz.transform(F["params"][te]) * np.sqrt(1 / F["params"].shape[1])])
    pred["knn_combo"] = knn(comb_tr, y[tr], comb_te, sims_tr, sims_te, k=10)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fs in ("params", "lin", "params+lin"):
            for name, m in models().items():
                m.fit(F[fs][tr], np.log1p(np.clip(y[tr], 0, None)))
                pred[f"{name}[{fs}]"] = np.expm1(m.predict(F[fs][te]))

    res = {}
    cols = [c for c in pred.columns if c not in ("name", "split", "qbar")]
    for split, gdf in pred.groupby("split"):
        yy = gdf.qbar.to_numpy()
        res[split] = {
            c: rmse_ci(yy, gdf[c].to_numpy()) | {"vs_knn_gamma": paired(yy, gdf[c].to_numpy(), gdf.knn_gamma.to_numpy())}
            for c in cols
        }
    pred["kind"] = kind
    return res, pred


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    out, frames = {}, []
    for kind in ("adiabatic", "kinetic"):
        out[kind], p = run_kind(kind)
        frames.append(p)
        for split, r in out[kind].items():
            print(f"== {kind} {split}")
            for c, v in sorted(r.items(), key=lambda kv: kv[1]["rmse"]):
                pv = v["vs_knn_gamma"]
                print(f"  {c:22s} {v['rmse']:6.1f} [{v['ci_low']:.1f},{v['ci_high']:.1f}]  vs kNN-γ d={pv['rmse_diff']:+.1f} bp={pv['bootstrap_p']:.3f} wp={pv['wilcoxon_p'] if pv['wilcoxon_p'] is None else round(pv['wilcoxon_p'], 3)}")
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    out["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    out["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v7_regressors.csv", index=False)
    print(out["runtime"])


if __name__ == "__main__":
    main()
