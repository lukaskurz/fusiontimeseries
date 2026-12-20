"""Experiment thesis_v23_saturation_time: predict log saturation time from linear data.

    uv run --no-sync python -m fusiontimeseries.thesis.run_saturation_time
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import is_sibling
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import PARAMS, SEED, features, models
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v23_saturation_time"


def main() -> None:
    t0 = time.perf_counter()
    res, frames = {}, []
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False)
                if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None and s.saturation_time is not None and np.isfinite(s.saturation_time)]
        F = features(sims, kind)
        y = np.log(np.array([s.saturation_time for s in sims], float))
        sp = np.array([s.split for s in sims])
        tr, te = sp == "train", sp != "train"
        gmax = np.array([np.nanmax(np.nan_to_num(np.asarray(s.lin_gamma, float)[1:], nan=0.0)) for s in sims])
        lg = np.log(np.clip(gmax, 1e-3, None))
        P = {"const": np.full(len(sims), np.median(y[tr]))}
        b, a = np.polyfit(lg[tr], y[tr], 1)
        P["gamma"] = a + b * lg
        g = StandardScaler().fit(F["_gamma"][tr])
        pz = StandardScaler().fit(F["params"][tr])
        X = np.hstack([g.transform(F["_gamma"]) * np.sqrt(0.5 / 32), pz.transform(F["params"]) * np.sqrt(1 / len(PARAMS[kind]))])
        tri = np.where(tr)[0]
        P["knn"] = np.zeros(len(sims))
        for i in range(len(sims)):
            al = [j for j in tri if j != i and not is_sibling(sims[j], sims[i])]
            P["knn"][i] = np.median(y[np.array(al)[np.argsort(np.linalg.norm(X[al] - X[i], axis=1), kind="stable")[:10]]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P["gp[params+lin]"] = clone(models()["gp"]).fit(F["params+lin"][tr], y[tr]).predict(F["params+lin"])
            P["boost[params+lin]"] = HistGradientBoostingRegressor(learning_rate=0.1, min_samples_leaf=20, random_state=SEED).fit(F["params+lin"][tr], y[tr]).predict(F["params+lin"])
        res[kind] = {"gamma_fit": {"a": float(a), "b": float(b)}, "n_train": int(tr.sum())}
        for split in ("test_id", "test_ood"):
            m = sp == split
            r = {k: rmse_ci(y[m], v[m]) | {"median_abs_dt": float(np.median(np.abs(np.exp(v[m]) - np.exp(y[m]))))} for k, v in P.items()}
            r["vs_const"] = {k: paired(y[m], P[k][m], P["const"][m]) for k in P if k != "const"}
            r["vs_gamma"] = {k: paired(y[m], P[k][m], P["gamma"][m]) for k in P if k not in ("const", "gamma")}
            res[kind][split] = r
            print(f"== {kind} {split} (n={m.sum()}): " + "  ".join(f"{k} {r[k]['rmse']:.3f} (|dt| {r[k]['median_abs_dt']:.0f})" for k in P))
            print("   vs const: " + "  ".join(f"{k} d={p['rmse_diff']:+.3f} bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g}" for k, p in r["vs_const"].items()))
            print("   vs gamma: " + "  ".join(f"{k} d={p['rmse_diff']:+.3f} bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g}" for k, p in r["vs_gamma"].items()))
        print(f"   log t_sat = {a:.2f} + {b:.2f} log gamma_max; corr {np.corrcoef(lg[tr], y[tr])[0, 1]:.2f}")
        frames.append(pd.DataFrame({"kind": kind, "name": [s.name for s in sims], "split": sp, "log_tsat": y} | P))
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v23_saturation_time.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
