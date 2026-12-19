"""Experiment thesis_v17_honest_pick: model choice by sibling-grouped train CV, test scored once.

    uv run --no-sync python -m fusiontimeseries.thesis.run_honest_pick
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
from sklearn.model_selection import GroupKFold

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations, summary
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_ky_rule import mode_rows
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import PARAMS, SEED, features, models
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v17_honest_pick"


def boost() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(learning_rate=0.1, min_samples_leaf=20, random_state=SEED)


def fit_predict(name: str, F: dict, y: np.ndarray, ql: np.ndarray, spec: list, sims: list, fit_idx: np.ndarray, pred_idx: np.ndarray) -> np.ndarray:
    """Fit candidate `name` on fit_idx, predict Q-bar on pred_idx."""
    ly = np.log1p(np.clip(y, 0, None))
    base = np.log1p(np.clip(ql, 0, None))
    model, fs = name.split("[")[0], name.split("[")[1].rstrip("]") if "[" in name else None
    if name == "ql":
        return ql[pred_idx]
    if model == "rule_boost":
        Xr, yr = [], []
        for i in fit_idx:
            if spec[i] is None:
                continue
            ky = np.asarray(sims[i].lin_ky, float)
            Xr.append(mode_rows(sims[i], F["params"][i]))
            yr.append(np.log1p(np.clip(np.asarray(spec[i], float)[ky > 0], 0, None)))
        m = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, min_samples_leaf=40, random_state=SEED).fit(np.vstack(Xr), np.concatenate(yr))
        return np.array([np.clip(np.expm1(m.predict(mode_rows(sims[i], F["params"][i]))), 0, None).sum() for i in pred_idx])
    est = boost() if model == "boost" else models()["gp" if model.startswith("gp") else model]
    if model == "gp_resid":
        return np.expm1(base[pred_idx] + clone(est).fit(F[fs][fit_idx], (ly - base)[fit_idx]).predict(F[fs][pred_idx]))
    return np.expm1(clone(est).fit(F[fs][fit_idx], ly[fit_idx]).predict(F[fs][pred_idx]))


CANDIDATES = ["ridge[params+lin]", "boost[params]", "boost[params+lin]", "gp[params]", "gp[params+lin]", "gp[lin]",
              "gp_resid[params]", "gp_resid[params+lin]", "rule_boost", "ql"]


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    res, frames = {}, []
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        F = features(sims, kind)
        tab = summary(kind)
        y = np.array([s.qbar for s in sims])
        sp = np.array([s.split for s in sims])
        tri = np.where(sp == "train")[0]
        spec = []
        for s in sims:
            v = tab.loc[s.name, "Qi_ky"] if s.name in tab.index else None
            spec.append(None if v is None or np.all(pd.isna(v)) else v)
        groups = np.array([hash(tuple(np.round(F["params"][i], 4))) for i in tri])
        cv = {c: np.zeros(len(sims)) for c in CANDIDATES}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for f_tr, f_te in GroupKFold(5).split(tri, groups=groups):
                fit_idx, pred_idx = tri[f_tr], tri[f_te]
                raw = np.array([q_ql_raw(s) for s in sims])
                ql = fit_scale(raw[fit_idx], y[fit_idx]) * raw
                for c in CANDIDATES:
                    cv[c][pred_idx] = fit_predict(c, F, y, ql, spec, sims, fit_idx, pred_idx)
            cv_rmse = {c: float(np.sqrt(np.mean((cv[c][tri] - y[tri]) ** 2))) for c in CANDIDATES}
            pick = min(CANDIDATES, key=cv_rmse.get)
            raw = np.array([q_ql_raw(s) for s in sims])
            ql = fit_scale(raw[tri], y[tri]) * raw
            tei = np.where(sp != "train")[0]
            test = {c: fit_predict(c, F, y, ql, spec, sims, tri, tei) for c in CANDIDATES}
        df = pd.DataFrame({"name": [sims[i].name for i in tei], "split": sp[tei], "qbar": y[tei]} | test)
        res[kind] = {"cv_rmse": cv_rmse, "pick": pick}
        print(f"== {kind}: CV RMSE " + "  ".join(f"{c} {v:.1f}" for c, v in sorted(cv_rmse.items(), key=lambda x: x[1])) + f"\n   pick: {pick}")
        for split in ("test_id", "test_ood"):
            g = df[df.split == split]
            yy = g.qbar.to_numpy()
            r = {c: rmse_ci(yy, g[c].to_numpy()) for c in CANDIDATES}
            oracle = min(CANDIDATES, key=lambda c: r[c]["rmse"])
            r["pick_vs_ql"] = paired(yy, g[pick].to_numpy(), g["ql"].to_numpy())
            r["best_on_test"] = oracle
            res[kind][split] = r
            p = r["pick_vs_ql"]
            print(f"   {split}: pick {pick} {r[pick]['rmse']:.1f} [{r[pick]['ci_low']:.1f},{r[pick]['ci_high']:.1f}] vs QL {r['ql']['rmse']:.1f} d={p['rmse_diff']:+.1f} bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g} | best on test (optimistic): {oracle} {r[oracle]['rmse']:.1f}")
        df["kind"] = kind
        frames.append(df)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v17_honest_pick.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
