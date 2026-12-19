"""Experiment thesis_v15_physics_residual: direct vs QL-residual regression.

    uv run --no-sync python -m fusiontimeseries.thesis.run_physics_residual
"""

from __future__ import annotations

import json
import resource
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import SEED, features, models
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v15_physics_residual"


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    res, frames = {}, []
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        F = features(sims, kind)
        y = np.array([s.qbar for s in sims])
        sp = np.array([s.split for s in sims])
        tr = sp == "train"
        raw = np.array([q_ql_raw(s) for s in sims])
        ql = fit_scale(raw[tr], y[tr]) * raw
        F["params+logql"] = np.hstack([F["params"], np.log(np.clip(raw, 1e-6, None))[:, None]])
        ly = np.log1p(np.clip(y, 0, None))
        base = np.log1p(np.clip(ql, 0, None))
        cands = {
            "gp[params+lin]": (models()["gp"], "params+lin"),
            "gp[params]": (models()["gp"], "params"),
            "boost[params+lin]": (HistGradientBoostingRegressor(learning_rate=0.1, min_samples_leaf=20, random_state=SEED), "params+lin"),
            "gp[params+logql]": (models()["gp"], "params+logql"),
        }
        df = pd.DataFrame({"name": [s.name for s in sims], "split": sp, "qbar": y, "ql": ql})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, (m, fs) in cands.items():
                df[f"{name}:direct"] = np.expm1(clone(m).fit(F[fs][tr], ly[tr]).predict(F[fs]))
                if name != "gp[params+logql]":
                    df[f"{name}:resid"] = np.expm1(base + clone(m).fit(F[fs][tr], (ly - base)[tr]).predict(F[fs]))
        res[kind] = {}
        for split in ("test_id", "test_ood"):
            g = df[df.split == split]
            yy = g.qbar.to_numpy()
            cols = [c for c in df.columns if ":" in c] + ["ql"]
            r = {c: rmse_ci(yy, g[c].to_numpy()) for c in cols}
            r["resid_vs_direct"] = {n: paired(yy, g[f"{n}:resid"].to_numpy(), g[f"{n}:direct"].to_numpy()) for n in cands if f"{n}:resid" in g}
            res[kind][split] = r
            print(f"== {kind} {split}: QL {r['ql']['rmse']:.1f}, gp[params+logql] {r['gp[params+logql]:direct']['rmse']:.1f}")
            for n, p in r["resid_vs_direct"].items():
                print(f"  {n:18s} direct {p['rmse_b']:6.1f}  resid {p['rmse_a']:6.1f}  d={p['rmse_diff']:+.1f} [{p['diff_ci_low']:.1f},{p['diff_ci_high']:.1f}] bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g}")
        df["kind"] = kind
        frames.append(df)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v15_physics_residual.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
