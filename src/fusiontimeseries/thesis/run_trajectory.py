"""Experiment thesis_v9_trajectory: whole-trace prediction from t = 0, TSFM vs trajectory baselines.

    uv run --no-sync python -m fusiontimeseries.thesis.run_trajectory
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline, make_chronos2_pipeline
from fusiontimeseries.thesis.data import DATA_DIR, DT, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, _device, is_sibling
from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import PARAMS, features

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v9_trajectory"
K = 5
N_BOOT = 10_000


def shape_stats(x: np.ndarray) -> dict[str, float]:
    sm = np.convolve(x, np.ones(5) / 5, mode="same")
    mx = float(np.max(x))
    onset = int(np.argmax(x > 0.1 * mx)) if mx > 0 else 0
    return {"onset_t": (onset + 1) * DT, "peak_t": (int(np.argmax(sm)) + 1) * DT, "peak_h": float(np.max(sm))}


def errors(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    a, b = shape_stats(y), shape_stats(p)
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    return {
        "trace_rmse": rmse,
        "trace_nrmse": rmse / max(float(np.max(y)), 1.0),
        "onset_err": abs(a["onset_t"] - b["onset_t"]),
        "peak_t_err": abs(a["peak_t"] - b["peak_t"]),
        "peak_h_err": abs(a["peak_h"] - b["peak_h"]),
    }


def mean_ci(v: np.ndarray, seed: int = 0) -> dict:
    idx = np.random.default_rng(seed).integers(0, len(v), (N_BOOT, len(v)))
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return {"n": int(len(v)), "mean": float(v.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def paired_mean(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict:
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), (N_BOOT, len(d)))
    bd = d[idx].mean(1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    try:
        w = float(stats.wilcoxon(d).pvalue) if not np.allclose(d, 0) else 1.0
    except ValueError:
        w = None
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "bootstrap_p": min(1.0, 2 * min(float(np.mean(bd <= 0)), float(np.mean(bd >= 0)))), "wilcoxon_p": w}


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
        d = np.linalg.norm(X[al] - X[i], axis=1)
        picked = [sims[al[j]] for j in np.argsort(d, kind="stable")[:K]]  # nearest first
        traces = np.stack([p.qi[:HORIZON] for p in picked])
        y = q.qi[:HORIZON]
        preds = {
            "tsfm": forecast_t0(predict, list(traces[::-1])),  # nearest last
            "mean5": traces.mean(0),
            "median5": np.median(traces, 0),
            "nn1": traces[0],
        }
        for m, p in preds.items():
            rows.append({"kind": kind, "split": q.split, "name": q.name, "method": m} | errors(y, p))
    return pd.DataFrame(rows)


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    predict = chronos2_predict_from_pipeline(make_chronos2_pipeline(_device()), "mean")
    df = pd.concat([run_kind(k, predict) for k in ("adiabatic", "kinetic")])
    metrics = ["trace_rmse", "trace_nrmse", "onset_err", "peak_t_err", "peak_h_err"]
    res: dict = {}
    for (kind, split), g in df.groupby(["kind", "split"]):
        piv = {m: g[g.method == m].sort_values("name") for m in g.method.unique()}
        r = res.setdefault(kind, {}).setdefault(split, {})
        for met in metrics:
            r[met] = {m: mean_ci(piv[m][met].to_numpy()) for m in piv}
            r[met]["tsfm_vs"] = {m: paired_mean(piv["tsfm"][met].to_numpy(), piv[m][met].to_numpy()) for m in piv if m != "tsfm"}
        print(f"== {kind} {split} (n={len(piv['tsfm'])})")
        for met in metrics:
            line = "  ".join(f"{m} {r[met][m]['mean']:.3g}" for m in ("tsfm", "mean5", "median5", "nn1"))
            best = min(("mean5", "median5", "nn1"), key=lambda m: r[met][m]["mean"])
            p = r[met]["tsfm_vs"][best]
            print(f"  {met:12s} {line} | tsfm vs {best}: d={p['diff']:+.3g} [{p['ci_low']:.3g},{p['ci_high']:.3g}] bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']}")
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    res["hardware"] = hardware() | {"device": _device()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    df.to_csv(DATA_DIR / "results" / "thesis_v9_trajectory.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
