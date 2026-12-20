"""Experiment thesis_v24_transfer: per-k_y rule trained jointly on adiabatic + kinetic modes.

    uv run --no-sync python -m fusiontimeseries.thesis.run_transfer
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations, summary
from fusiontimeseries.thesis.run_ky_rule import mode_rows
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import PARAMS, SEED
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v24_transfer"
ADI_FIXED = {"te_ti": 1.0, "eps": 0.19, "beta": 0.0, "collisionality": 0.0}


def pvec(s, kind):
    v = [s.params.get(p, ADI_FIXED.get(p, np.nan) if kind == "adiabatic" else np.nan) for p in PARAMS["kinetic"]]
    return np.array(v + [1.0 if kind == "adiabatic" else 0.0], float)


def main() -> None:
    t0 = time.perf_counter()
    data = {}
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        tab = summary(kind)
        rows, tgts = [], []
        for s in sims:
            v = tab.loc[s.name, "Qi_ky"] if s.name in tab.index else None
            ok = s.split == "train" and v is not None and not np.all(pd.isna(v))
            if ok:
                ky = np.asarray(s.lin_ky, float)
                rows.append(mode_rows(s, pvec(s, kind)))
                tgts.append(np.log1p(np.clip(np.asarray(v, float)[ky > 0], 0, None)))
        data[kind] = {"sims": sims, "X": np.vstack(rows), "y": np.concatenate(tgts)}
    fits = {}
    for name, kinds in {"adi_only": ["adiabatic"], "kin_only": ["kinetic"], "joint": ["adiabatic", "kinetic"]}.items():
        X = np.vstack([data[k]["X"] for k in kinds])
        y = np.concatenate([data[k]["y"] for k in kinds])
        fits[name] = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, min_samples_leaf=40, random_state=SEED).fit(X, y)
    res, frames = {}, []
    for kind, own in (("adiabatic", "adi_only"), ("kinetic", "kin_only")):
        sims = [s for s in data[kind]["sims"] if s.split != "train"]
        pred = {n: np.array([np.clip(np.expm1(m.predict(mode_rows(s, pvec(s, kind)))), 0, None).sum() for s in sims]) for n, m in fits.items()}
        df = pd.DataFrame({"kind": kind, "name": [s.name for s in sims], "split": [s.split for s in sims], "qbar": [s.qbar for s in sims]} | pred)
        frames.append(df)
        res[kind] = {}
        for split, g in df.groupby("split"):
            yy = g.qbar.to_numpy()
            r = {n: rmse_ci(yy, g[n].to_numpy()) for n in fits}
            r["joint_vs_own"] = paired(yy, g["joint"].to_numpy(), g[own].to_numpy())
            res[kind][split] = r
            p = r["joint_vs_own"]
            print(f"== {kind} {split} (n={len(g)}): " + "  ".join(f"{n} {r[n]['rmse']:.1f}" for n in fits)
                  + f" | joint vs {own} d={p['rmse_diff']:+.1f} [{p['diff_ci_low']:.1f},{p['diff_ci_high']:.1f}] bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g}")
    res["n_mode_rows"] = {k: int(len(v["y"])) for k, v in data.items()}
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v24_transfer.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
