"""Experiment thesis_v13_fullres: dt 0.4 (800-step) vs dt 1.2 traces for the t = 0 Chronos-2 (pilot, n = 10).

    uv run --no-sync python -m fusiontimeseries.thesis.run_fullres
"""

from __future__ import annotations

import json
import re
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline, make_chronos2_pipeline
from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import _device, is_sibling
from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import PARAMS, features
from fusiontimeseries.thesis.run_seeded import forecast_seeded
from fusiontimeseries.thesis.run_trajectory import mean_ci, paired_mean
from fusiontimeseries.thesis.stats import paired, rmse_ci

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "thesis_v13_fullres"
RAW = REPO / "data" / "flux" / "raw"
K = 5
RES = {"dt12": (266, 80, 10), "dt04": (798, 240, 30)}  # horizon, Q-bar tail, seed length


def raw_trace(name: str) -> np.ndarray | None:
    m = re.fullmatch(r"iteration_(\d+)", name)
    p = RAW / f"fluxes_{m.group(1)}.dat" if m else None
    return np.loadtxt(p)[:, 1] if p and p.exists() else None


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    predict = chronos2_predict_from_pipeline(make_chronos2_pipeline(_device()), "mean")
    sims = [s for s in load_simulations("adiabatic", with_trace_only=False) if s.lin_ky is not None]
    F = features(sims, "adiabatic")
    sp = np.array([s.split for s in sims])
    tr = sp == "train"
    g = StandardScaler().fit(F["_gamma"][tr])
    pz = StandardScaler().fit(F["params"][tr])
    X = np.hstack([g.transform(F["_gamma"]) * np.sqrt(0.5 / 32), pz.transform(F["params"]) * np.sqrt(1 / len(PARAMS["adiabatic"]))])
    raw = {s.name: raw_trace(s.name) for s in sims}
    ok = {n for n, r in raw.items() if r is not None and len(r) >= 800}
    pool = [i for i in np.where(tr)[0] if sims[i].name in ok]
    queries = [i for i in np.where(sp == "test_id")[0] if sims[i].name in ok]
    rows = []
    for i in queries:
        q = sims[i]
        al = [j for j in pool if not is_sibling(sims[j], q)]
        picked = [sims[al[j]] for j in np.argsort(np.linalg.norm(X[al] - X[i], axis=1), kind="stable")[:K]]
        truth12 = raw[q.name][2::3][:266]
        for res, (H, tail, s) in RES.items():
            traces = np.stack([raw[p.name][2::3][:H] if res == "dt12" else raw[p.name][:H] for p in picked])
            med = np.median(traces, 0)
            preds = {"median5": med, "tsfm": forecast_t0(predict, list(traces[::-1]), H),
                     "tsfm_seeded": forecast_seeded(predict, list(traces[::-1]), med[:s], H)}
            for m, p in preds.items():
                p12 = p if res == "dt12" else p[2::3][:266]
                rows.append({"name": q.name, "qbar": q.qbar, "res": res, "method": m,
                             "qbar_pred": float(np.mean(p[-tail:])),
                             "trace_rmse": float(np.sqrt(np.mean((p12 - truth12) ** 2)))})
        print(f"{q.name} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    res: dict = {"n_queries": len(queries), "n_pool": len(pool)}
    for m in ("median5", "tsfm", "tsfm_seeded"):
        a = df[(df.method == m) & (df.res == "dt04")].sort_values("name")
        b = df[(df.method == m) & (df.res == "dt12")].sort_values("name")
        y = a.qbar.to_numpy()
        res[m] = {
            "qbar_rmse_dt04": rmse_ci(y, a.qbar_pred.to_numpy()), "qbar_rmse_dt12": rmse_ci(y, b.qbar_pred.to_numpy()),
            "qbar_dt04_vs_dt12": paired(y, a.qbar_pred.to_numpy(), b.qbar_pred.to_numpy()),
            "trace_dt04": mean_ci(a.trace_rmse.to_numpy()), "trace_dt12": mean_ci(b.trace_rmse.to_numpy()),
            "trace_dt04_vs_dt12": paired_mean(a.trace_rmse.to_numpy(), b.trace_rmse.to_numpy()),
        }
        r = res[m]
        print(f"  {m:12s} Q̄ dt0.4 {r['qbar_rmse_dt04']['rmse']:.1f} vs dt1.2 {r['qbar_rmse_dt12']['rmse']:.1f} (d={r['qbar_dt04_vs_dt12']['rmse_diff']:+.1f}, bp={r['qbar_dt04_vs_dt12']['bootstrap_p']:.3f}) | trace {r['trace_dt04']['mean']:.1f} vs {r['trace_dt12']['mean']:.1f} (d={r['trace_dt04_vs_dt12']['diff']:+.1f}, bp={r['trace_dt04_vs_dt12']['bootstrap_p']:.3f})")
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    res["hardware"] = hardware() | {"device": _device()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    df.to_csv(DATA_DIR / "results" / "thesis_v13_fullres.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
