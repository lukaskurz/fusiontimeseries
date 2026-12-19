"""Experiment thesis_v10_seeded: t = 0 TSFM seeded with the first s points of the retrieved median trace.

    uv run --no-sync python -m fusiontimeseries.thesis.run_seeded
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline, make_chronos2_pipeline
from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, TAIL, TGT, _device, is_sibling
from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import PARAMS, features
from fusiontimeseries.thesis.run_trajectory import errors, mean_ci, paired_mean
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v10_seeded"
K = 5
SEEDS = (10, 20, 40)


def forecast_seeded(predict, examples: list[np.ndarray], seed: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    seq = np.concatenate(examples).astype(np.float64)
    sc = StandardScaler().fit(seq.reshape(-1, 1))
    ctx_n = sc.transform(seq.reshape(-1, 1)).ravel()
    q = sc.transform(seed.reshape(-1, 1)).ravel()
    while len(q) < horizon:
        p = np.asarray(predict(np.concatenate([ctx_n, q]).astype(np.float32), TGT), dtype=np.float64).ravel()
        q = np.concatenate([q, p])
    return sc.inverse_transform(q[:horizon].reshape(-1, 1)).ravel()


def run_kind(kind: str, predict) -> pd.DataFrame:
    sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
    F = features(sims, kind)
    sp = np.array([s.split for s in sims])
    tr = sp == "train"
    g = StandardScaler().fit(F["_gamma"][tr])
    pz = StandardScaler().fit(F["params"][tr])
    X = np.hstack([g.transform(F["_gamma"]) * np.sqrt(0.5 / 32), pz.transform(F["params"]) * np.sqrt(1 / len(PARAMS[kind]))])
    pool = [i for i in np.where(tr)[0] if len(sims[i].qi) >= HORIZON]
    rows = []
    for i in np.where(~tr)[0]:
        q = sims[i]
        if len(q.qi) < HORIZON:
            continue
        al = [j for j in pool if not is_sibling(sims[j], q)]
        picked = [sims[al[j]] for j in np.argsort(np.linalg.norm(X[al] - X[i], axis=1), kind="stable")[:K]]
        traces = np.stack([p.qi[:HORIZON] for p in picked])
        med = np.median(traces, 0)
        preds = {"median5": med, "mean5": traces.mean(0), "tsfm_s0": forecast_t0(predict, list(traces[::-1]))}
        for s in SEEDS:
            preds[f"tsfm_s{s}"] = forecast_seeded(predict, list(traces[::-1]), med[:s])
        for m, p in preds.items():
            rows.append({"kind": kind, "split": q.split, "name": q.name, "qbar": q.qbar, "method": m,
                         "qbar_pred": float(np.mean(p[-TAIL:]))} | errors(q.qi[:HORIZON], p))
    return pd.DataFrame(rows)


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    predict = chronos2_predict_from_pipeline(make_chronos2_pipeline(_device()), "mean")
    df = pd.concat([run_kind(k, predict) for k in ("adiabatic", "kinetic")])
    mets = ["trace_rmse", "onset_err", "peak_t_err", "peak_h_err"]
    res: dict = {}
    for (kind, split), g in df.groupby(["kind", "split"]):
        piv = {m: x.sort_values("name") for m, x in g.groupby("method")}
        r = res.setdefault(kind, {}).setdefault(split, {})
        y = piv["median5"].qbar.to_numpy()
        r["qbar_rmse"] = {m: rmse_ci(y, piv[m].qbar_pred.to_numpy()) for m in piv}
        r["qbar_vs_median5"] = {m: paired(y, piv[m].qbar_pred.to_numpy(), piv["median5"].qbar_pred.to_numpy()) for m in piv if m != "median5"}
        for met in mets:
            r[met] = {m: mean_ci(piv[m][met].to_numpy()) for m in piv}
            r[met + "_vs_median5"] = {m: paired_mean(piv[m][met].to_numpy(), piv["median5"][met].to_numpy()) for m in piv if m != "median5"}
        print(f"== {kind} {split}")
        order = ["median5", "mean5", "tsfm_s0"] + [f"tsfm_s{s}" for s in SEEDS]
        print("  Q̄ RMSE    " + "  ".join(f"{m} {r['qbar_rmse'][m]['rmse']:.1f}" for m in order))
        for met in mets:
            print(f"  {met:10s} " + "  ".join(f"{m} {r[met][m]['mean']:.3g}" for m in order))
        best = min((f"tsfm_s{s}" for s in SEEDS), key=lambda m: r["trace_rmse"][m]["mean"])
        p, pq = r["trace_rmse_vs_median5"][best], r["qbar_vs_median5"][best]
        print(f"  best seeded {best}: trace d={p['diff']:+.2f} [{p['ci_low']:.2f},{p['ci_high']:.2f}] bp={p['bootstrap_p']:.3f} | Q̄ d={pq['rmse_diff']:+.2f} bp={pq['bootstrap_p']:.3f}")
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    res["hardware"] = hardware() | {"device": _device()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    df.to_csv(DATA_DIR / "results" / "thesis_v10_seeded.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
