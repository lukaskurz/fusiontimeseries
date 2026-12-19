"""Experiment thesis_v16_ky_rule: per-k_y learned saturation rule vs direct regressors.

    uv run --no-sync python -m fusiontimeseries.thesis.run_ky_rule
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
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations, summary
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import PARAMS, SEED, features, models
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v16_ky_rule"


def mode_rows(sim, params: np.ndarray) -> np.ndarray:
    ky = np.asarray(sim.lin_ky, float)
    g = np.nan_to_num(np.asarray(sim.lin_gamma, float))
    w = np.nan_to_num(np.asarray(sim.lin_weight, float))
    om = np.nan_to_num(np.asarray(sim.lin_omega, float))
    m = ky > 0
    ql = np.log(np.clip(w[m] * np.clip(g[m], 0, None) / ky[m] ** 2, 1e-8, None))
    return np.column_stack([ky[m], g[m], om[m], w[m], ql, np.repeat(params[None], m.sum(), 0)])


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    res, frames = {}, []
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        F = features(sims, kind)
        tab = summary(kind)
        y = np.array([s.qbar for s in sims])
        sp = np.array([s.split for s in sims])
        tr = sp == "train"
        spec = [tab.loc[s.name, "Qi_ky"] if s.name in tab.index else None for s in sims]
        has = np.array([v is not None and not np.all(pd.isna(v)) for v in spec])
        Xr, yr = [], []
        for i in np.where(tr & has)[0]:
            ky = np.asarray(sims[i].lin_ky, float)
            Xr.append(mode_rows(sims[i], F["params"][i]))
            yr.append(np.log1p(np.clip(np.asarray(spec[i], float)[ky > 0], 0, None)))
        Xr, yr = np.vstack(Xr), np.concatenate(yr)
        rules = {
            "rule_boost": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, min_samples_leaf=40, random_state=SEED).fit(Xr, yr),
            "rule_loglin": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(Xr, yr),
        }
        df = pd.DataFrame({"name": [s.name for s in sims], "split": sp, "qbar": y})
        share_err = {r: [] for r in rules}
        for r, m in rules.items():
            preds = []
            for i, s in enumerate(sims):
                p = np.clip(np.expm1(m.predict(mode_rows(s, F["params"][i]))), 0, None)
                preds.append(p.sum())
                if not tr[i] and has[i]:
                    ky = np.asarray(s.lin_ky, float)
                    t = np.clip(np.asarray(spec[i], float)[ky > 0], 0, None)
                    if t.sum() > 1 and p.sum() > 0:
                        share_err[r].append((s.name, float(np.abs(p / p.sum() - t / t.sum()).sum() / 2)))
            df[r] = preds
        ly = np.log1p(np.clip(y, 0, None))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            direct = {"boost[params+lin]": (HistGradientBoostingRegressor(learning_rate=0.1, min_samples_leaf=20, random_state=SEED), "params+lin"),
                      "gp[params+lin]": (models()["gp"], "params+lin"), "gp[params]": (models()["gp"], "params")}
            for n, (m, fs) in direct.items():
                df[n] = np.expm1(clone(m).fit(F[fs][tr], ly[tr]).predict(F[fs]))
        raw = np.array([q_ql_raw(s) for s in sims])
        df["ql"] = fit_scale(raw[tr], y[tr]) * raw
        res[kind] = {"n_train_modes": int(len(yr)), "n_train_runs": int((tr & has).sum())}
        for split in ("test_id", "test_ood"):
            g = df[df.split == split]
            yy = g.qbar.to_numpy()
            cols = list(rules) + list(direct) + ["ql"]
            r = {c: rmse_ci(yy, g[c].to_numpy()) for c in cols}
            best = min(direct, key=lambda c: r[c]["rmse"])
            r["best_direct"] = best
            r["rule_vs_best_direct"] = {k: paired(yy, g[k].to_numpy(), g[best].to_numpy()) for k in rules}
            names = set(g.name)
            r["share_err"] = {k: {"n": len(v := [e for nm, e in share_err[k] if nm in names]), "mean": float(np.mean(v)) if v else None} for k in rules}
            res[kind][split] = r
            p = r["rule_vs_best_direct"]["rule_boost"]
            print(f"== {kind} {split} (n={len(g)}): " + "  ".join(f"{c} {r[c]['rmse']:.1f}" for c in cols)
                  + f"\n   rule_boost vs {best}: d={p['rmse_diff']:+.1f} [{p['diff_ci_low']:.1f},{p['diff_ci_high']:.1f}] bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g} | spectrum share error {r['share_err']}")
        df["kind"] = kind
        frames.append(df)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v16_ky_rule.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
