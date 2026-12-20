"""Experiment thesis_v26_nnsat: per-k_y saturated-potential rule with gamma_max / ky_max normalization.

    uv run --no-sync python -m fusiontimeseries.thesis.run_nnsat
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations, summary
from fusiontimeseries.thesis.run_ky_rule import mode_rows
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import SEED, features
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v26_nnsat"


def norm_rows(s, params):
    """Return (X, W, scale, Qi mask) for modes with ky > 0, or None if the run is stable."""
    ky = np.asarray(s.lin_ky, float)
    m = ky > 0
    ky, g = ky[m], np.nan_to_num(np.asarray(s.lin_gamma, float))[m]
    om = np.nan_to_num(np.asarray(s.lin_omega, float))[m]
    w = np.nan_to_num(np.asarray(s.lin_weight, float))[m]
    gp = np.clip(g, 0, None)
    if gp.max() <= 0:
        return None
    i = int(np.argmax(gp / ky))
    gmax, kmax = gp[i], ky[i]
    X = np.column_stack([ky / kmax, g / gmax, om / gmax, np.log(np.clip(w, 1e-8, None)), np.repeat(params[None], len(ky), 0)])
    return X, w, gmax / kmax**2, m


def main() -> None:
    t0 = time.perf_counter()
    res, frames = {}, []
    v16 = pd.read_csv(DATA_DIR / "results" / "thesis_v16_ky_rule.csv")
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        F = features(sims, kind)
        tab = summary(kind)
        sp = np.array([s.split for s in sims])
        Xp, yp, Xf, yf = [], [], [], []
        for i, s in enumerate(sims):
            v = tab.loc[s.name, "Qi_ky"] if s.name in tab.index else None
            if s.split != "train" or v is None or np.all(pd.isna(v)):
                continue
            r = norm_rows(s, F["params"][i])
            if r is None:
                continue
            X, w, scale, m = r
            q = np.asarray(v, float)[m]
            ok = (w > 1e-8) & (q > 1e-6)
            Xp.append(X[ok])
            yp.append(np.log(q[ok] / w[ok] / scale))
            Xf.append(X)
            yf.append(np.log1p(np.clip(q, 0, None)))
        Xp, yp, Xf, yf = map(np.vstack, (Xp, [y[:, None] for y in yp], Xf, [y[:, None] for y in yf]))
        yp, yf = yp.ravel(), yf.ravel()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            models = {
                "nnsat_mlp": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(24, 24), alpha=1e-3, early_stopping=True, max_iter=2000, random_state=SEED)).fit(Xp, yp),
                "nnsat_boost": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, min_samples_leaf=40, random_state=SEED).fit(Xp, yp),
                "normflux_boost": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, min_samples_leaf=40, random_state=SEED).fit(Xf, yf),
            }
        tei = np.where(sp != "train")[0]
        pred = {n: np.zeros(len(tei)) for n in models}
        for k, i in enumerate(tei):
            r = norm_rows(sims[i], F["params"][i])
            if r is None:
                continue
            X, w, scale, _ = r
            pos = w > 1e-8
            for n, m in models.items():
                p = m.predict(X)
                pred[n][k] = np.sum(w[pos] * scale * np.exp(np.clip(p[pos], -30, 30))) if n.startswith("nnsat") else np.clip(np.expm1(p), 0, None).sum()
        df = pd.DataFrame({"kind": kind, "name": [sims[i].name for i in tei], "split": sp[tei], "qbar": [sims[i].qbar for i in tei]} | pred)
        df["v16_rule_boost"] = df.name.map(v16[v16.kind == kind].set_index("name")["rule_boost"])
        res[kind] = {"n_mode_rows_potential": int(len(yp)), "n_mode_rows_flux": int(len(yf))}
        for split, g in df.groupby("split"):
            yy = g.qbar.to_numpy()
            names = list(models) + ["v16_rule_boost"]
            r = {n: rmse_ci(yy, g[n].to_numpy()) for n in names}
            r["vs_v16"] = {n: paired(yy, g[n].to_numpy(), g.v16_rule_boost.to_numpy()) for n in models}
            res[kind][split] = r
            print(f"== {kind} {split}: " + "  ".join(f"{n} {r[n]['rmse']:.1f}" for n in names))
            print("   vs v16: " + "  ".join(f"{n} {p['rmse_diff']:+.1f} [{p['diff_ci_low']:.1f},{p['diff_ci_high']:.1f}] bp {p['bootstrap_p']:.3f} wp {p['wilcoxon_p']:.2g}" for n, p in r["vs_v16"].items()))
        frames.append(df)
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v26_nnsat.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
