"""Experiment thesis_v12_stacking: stacked ensemble with and without the t = 0 TSFM.

    uv run --no-sync python -m fusiontimeseries.thesis.run_stacking
"""

from __future__ import annotations

import json
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline, make_chronos2_pipeline
from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, TAIL, _device, is_sibling
from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import PARAMS, SEED, features, models
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v12_stacking"
GP_PICK = {"adiabatic": "params+lin", "kinetic": "lin"}
K_TSFM, K_KNN = 5, 10


def boost() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(learning_rate=0.1, min_samples_leaf=20, random_state=SEED)


def run_kind(kind: str, predict) -> pd.DataFrame:
    sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
    F = features(sims, kind)
    y = np.array([s.qbar for s in sims])
    ly = np.log1p(np.clip(y, 0, None))
    sp = np.array([s.split for s in sims])
    tr, te = sp == "train", sp != "train"
    cv = KFold(5, shuffle=True, random_state=SEED)
    P = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, make, fs in (("boost", boost, "params+lin"), ("gp", lambda: models()["gp"], GP_PICK[kind])):
            p = np.zeros(len(sims))
            p[tr] = cross_val_predict(make(), F[fs][tr], ly[tr], cv=cv)
            p[te] = clone(make()).fit(F[fs][tr], ly[tr]).predict(F[fs][te])
            P[name] = np.expm1(p)
    g = StandardScaler().fit(F["_gamma"][tr])
    pz = StandardScaler().fit(F["params"][tr])
    X = np.hstack([g.transform(F["_gamma"]) * np.sqrt(0.5 / 32), pz.transform(F["params"]) * np.sqrt(1 / len(PARAMS[kind]))])
    tri = np.where(tr)[0]
    pool = [i for i in tri if len(sims[i].qi) >= HORIZON]
    P["knn"], P["tsfm"] = np.zeros(len(sims)), np.zeros(len(sims))
    for i in range(len(sims)):
        q = sims[i]
        al = [j for j in tri if j != i and not is_sibling(sims[j], q)]
        nb = np.array(al)[np.argsort(np.linalg.norm(X[al] - X[i], axis=1), kind="stable")[:K_KNN]]
        P["knn"][i] = y[nb].mean()
        alp = [j for j in pool if j != i and not is_sibling(sims[j], q)]
        order = np.argsort(np.abs(np.log(np.clip(y[alp], 1e-6, None)) - np.log(max(P["boost"][i], 1e-6))), kind="stable")[:K_TSFM]
        P["tsfm"][i] = float(np.mean(forecast_t0(predict, [sims[alp[j]].qi[:HORIZON] for j in order[::-1]])[-TAIL:]))
    df = pd.DataFrame({"name": [s.name for s in sims], "split": sp, "qbar": y} | P)
    weights = {}
    for stack, cols in (("stack_cheap", ["boost", "gp", "knn"]), ("stack_all", ["boost", "gp", "knn", "tsfm"])):
        A = np.column_stack([np.ones(len(sims))] + [np.log1p(np.clip(df[c].to_numpy(), 0, None)) for c in cols])
        # NNLS on the predictors; the intercept is allowed to be negative by splitting it into +/- columns
        A2 = np.column_stack([A[:, :1], -A[:, :1], A[:, 1:]])
        w, _ = nnls(A2[tr], ly[tr])
        df[stack] = np.expm1(A2 @ w)
        weights[stack] = {"intercept": float(w[0] - w[1])} | dict(zip(cols, map(float, w[2:])))
    df["kind"] = kind
    df.attrs["weights"] = weights
    return df


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    predict = chronos2_predict_from_pipeline(make_chronos2_pipeline(_device()), "mean")
    res, frames = {}, []
    for kind in ("adiabatic", "kinetic"):
        df = run_kind(kind, predict)
        frames.append(df)
        res[kind] = {"weights": df.attrs["weights"]}
        print(f"== {kind} weights {json.dumps(df.attrs['weights'])}")
        for split in ("test_id", "test_ood"):
            gdf = df[df.split == split]
            yy = gdf.qbar.to_numpy()
            r = {c: rmse_ci(yy, gdf[c].to_numpy()) for c in ("boost", "gp", "knn", "tsfm", "stack_cheap", "stack_all")}
            r["all_vs_cheap"] = paired(yy, gdf.stack_all.to_numpy(), gdf.stack_cheap.to_numpy())
            r["cheap_vs_boost"] = paired(yy, gdf.stack_cheap.to_numpy(), gdf.boost.to_numpy())
            res[kind][split] = r
            p = r["all_vs_cheap"]
            print(f"  {split}: " + "  ".join(f"{c} {r[c]['rmse']:.1f}" for c in ("boost", "gp", "knn", "tsfm", "stack_cheap", "stack_all"))
                  + f" | all vs cheap d={p['rmse_diff']:+.2f} [{p['diff_ci_low']:.2f},{p['diff_ci_high']:.2f}] bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']}")
        tr = df[df.split == "train"]
        res[kind]["train_oof_rmse"] = {c: float(np.sqrt(np.mean((tr[c] - tr.qbar) ** 2))) for c in ("boost", "gp", "knn", "tsfm", "stack_cheap", "stack_all")}
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    res["hardware"] = hardware() | {"device": _device()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v12_stacking.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
