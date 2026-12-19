"""Experiment thesis_v11_uncertainty: probabilistic Q-bar from GP, quantile boosting, kNN and Chronos-2.

    uv run --no-sync python -m fusiontimeseries.thesis.run_uncertainty
"""

from __future__ import annotations

import json
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import make_chronos2_pipeline
from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, TAIL, TGT, _device, is_sibling
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import PARAMS, SEED, features, models
from fusiontimeseries.thesis.run_trajectory import mean_ci, paired_mean

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v11_uncertainty"
LEVELS = np.round(np.arange(0.1, 0.91, 0.1), 2)
GP_PICK = {"adiabatic": "params+lin", "kinetic": "lin"}  # thesis_v8 CV picks
K_TSFM, K_KNN = 5, 10


def tsfm_quantiles(pipeline, examples: list[np.ndarray]) -> np.ndarray:
    """t = 0 rollout (mean fed back); returns Q-bar quantiles at LEVELS from the tail of the quantile tracks."""
    seq = np.concatenate(examples).astype(np.float64)
    sc = StandardScaler().fit(seq.reshape(-1, 1))
    ctx = sc.transform(seq.reshape(-1, 1)).ravel()
    levels = np.array(pipeline.quantiles)
    pick = [int(np.argmin(np.abs(levels - q))) for q in LEVELS]
    mean_track, q_tracks = [], []
    while sum(len(m) for m in mean_track) < HORIZON:
        inp = torch.tensor(np.concatenate([ctx, *mean_track]), dtype=torch.float32)[None, None]
        f = pipeline.predict(inputs=inp, prediction_length=TGT)[0][0].float().cpu().numpy()  # [n_q, TGT]
        mean_track.append(f.mean(0))
        q_tracks.append(f[pick])
    qt = np.concatenate(q_tracks, 1)[:, :HORIZON]
    qt = sc.inverse_transform(qt.reshape(-1, 1)).reshape(qt.shape)
    return np.sort(qt[:, -TAIL:].mean(1))


def pinball(y: float, q: np.ndarray) -> float:
    d = y - q
    return float(np.mean(np.maximum(LEVELS * d, (LEVELS - 1) * d)))


def run_kind(kind: str, pipeline) -> pd.DataFrame:
    sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
    F = features(sims, kind)
    y = np.array([s.qbar for s in sims])
    ly = np.log1p(np.clip(y, 0, None))
    sp = np.array([s.split for s in sims])
    tr, te = sp == "train", sp != "train"
    out: dict[str, np.ndarray] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = models()["gp"].fit(F[GP_PICK[kind]][tr], ly[tr])
        Xg = gp[0].transform(F[GP_PICK[kind]])
        mu, sd = gp[1].predict(Xg, return_std=True)
        out["gp"] = np.expm1(mu[:, None] + sd[:, None] * norm.ppf(LEVELS)[None])
        qb = []
        for a in LEVELS:
            m = HistGradientBoostingRegressor(loss="quantile", quantile=a, min_samples_leaf=20, random_state=SEED)
            qb.append(np.expm1(m.fit(F["params+lin"][tr], ly[tr]).predict(F["params+lin"])))
        out["qboost"] = np.sort(np.stack(qb, 1), 1)
    g = StandardScaler().fit(F["_gamma"][tr])
    pz = StandardScaler().fit(F["params"][tr])
    X = np.hstack([g.transform(F["_gamma"]) * np.sqrt(0.5 / 32), pz.transform(F["params"]) * np.sqrt(1 / len(PARAMS[kind]))])
    tri = np.where(tr)[0]
    pool = [i for i in tri if len(sims[i].qi) >= HORIZON]
    rows = []
    for i in np.where(te)[0]:
        q = sims[i]
        al = [j for j in tri if not is_sibling(sims[j], q)]
        nb = np.array(al)[np.argsort(np.linalg.norm(X[al] - X[i], axis=1), kind="stable")[:K_KNN]]
        knn_q = np.quantile(y[nb], LEVELS)
        alp = [j for j in pool if not is_sibling(sims[j], q)]
        level = out["gp"][i, len(LEVELS) // 2]
        order = np.argsort(np.abs(np.log(np.clip(y[alp], 1e-6, None)) - np.log(max(level, 1e-6))), kind="stable")[:K_TSFM]
        ts_q = tsfm_quantiles(pipeline, [sims[alp[j]].qi[:HORIZON] for j in order[::-1]])
        for name, qs in (("gp", out["gp"][i]), ("qboost", out["qboost"][i]), ("knn", knn_q), ("tsfm", ts_q)):
            rows.append({"kind": kind, "split": sp[i], "name": q.name, "qbar": y[i], "method": name,
                         "pinball": pinball(y[i], qs), "covered80": float(qs[0] <= y[i] <= qs[-1]),
                         "width80": float(qs[-1] - qs[0]), "median": float(qs[len(LEVELS) // 2])})
    return pd.DataFrame(rows)


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    pipeline = make_chronos2_pipeline(_device())
    df = pd.concat([run_kind(k, pipeline) for k in ("adiabatic", "kinetic")])
    res: dict = {}
    for (kind, split), g in df.groupby(["kind", "split"]):
        piv = {m: x.sort_values("name") for m, x in g.groupby("method")}
        r = res.setdefault(kind, {}).setdefault(split, {})
        for m, x in piv.items():
            r[m] = {"pinball": mean_ci(x.pinball.to_numpy()), "coverage80": float(x.covered80.mean()),
                    "width80": float(x.width80.mean()), "median_rmse": float(np.sqrt(np.mean((x["median"] - x.qbar) ** 2)))}
            if m != "gp":
                r[m]["pinball_vs_gp"] = paired_mean(x.pinball.to_numpy(), piv["gp"].pinball.to_numpy())
        print(f"== {kind} {split} (n={len(piv['gp'])})")
        for m in ("gp", "qboost", "knn", "tsfm"):
            v = r[m]
            vs = v.get("pinball_vs_gp")
            print(f"  {m:7s} pinball {v['pinball']['mean']:6.2f} [{v['pinball']['ci_low']:.2f},{v['pinball']['ci_high']:.2f}]  cov80 {v['coverage80']:.2f}  width {v['width80']:6.1f}  median RMSE {v['median_rmse']:6.1f}"
                  + (f" | vs gp d={vs['diff']:+.2f} bp={vs['bootstrap_p']:.3f}" if vs else ""))
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    res["hardware"] = hardware() | {"device": _device()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    df.to_csv(DATA_DIR / "results" / "thesis_v11_uncertainty.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
