"""Experiment thesis_v28_tabicl: TabICLv2 on the v17 features.

    uv run --no-sync --with tabicl python -m fusiontimeseries.thesis.run_tabicl
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import features
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v28_tabicl"
PICK = {"adiabatic": "gp_resid[params]", "kinetic": "rule_boost"}


def main() -> None:
    from tabicl import TabICLRegressor

    t0 = time.perf_counter()
    res, frames = {}, []
    v17 = pd.read_csv(DATA_DIR / "results" / "thesis_v17_honest_pick.csv")
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        F = features(sims, kind)
        y = np.array([s.qbar for s in sims])
        sp = np.array([s.split for s in sims])
        tr, te = sp == "train", sp != "train"
        raw = np.array([q_ql_raw(s) for s in sims])
        ql = fit_scale(raw[tr], y[tr]) * raw
        ly = np.log1p(np.clip(y, 0, None))
        base = np.log1p(np.clip(ql, 0, None))
        pred, lo, hi = {}, {}, {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for fs in ("params+lin", "params"):
                for resid in (False, True):
                    name = f"tabicl{'_resid' if resid else ''}[{fs}]"
                    tgt = ly - base if resid else ly
                    m = TabICLRegressor(device="cpu", random_state=42).fit(F[fs][tr], tgt[tr])
                    out = m.predict(F[fs][te], output_type=["mean", "quantiles"], alphas=[0.1, 0.9])
                    off = base[te] if resid else 0.0
                    pred[name] = np.expm1(out["mean"] + off)
                    q = np.asarray(out["quantiles"])
                    q = q if q.shape[0] == te.sum() else q.T
                    lo[name], hi[name] = np.expm1(q[:, 0] + off), np.expm1(q[:, 1] + off)
                    print(f"  {kind} {name} done ({time.perf_counter() - t0:.0f} s)", flush=True)
        df = pd.DataFrame({"kind": kind, "name": [s.name for s, k in zip(sims, te) if k], "split": sp[te], "qbar": y[te], "ql": ql[te]} | pred)
        df["v17_pick"] = df.name.map(v17[v17.kind == kind].set_index("name")[PICK[kind]])
        for n in pred:
            df[n + "_lo"], df[n + "_hi"] = lo[n], hi[n]
        res[kind] = {}
        for split, g in df.groupby("split"):
            yy = g.qbar.to_numpy()
            ms = list(pred) + ["ql", "v17_pick"]
            r = {m: rmse_ci(yy, g[m].to_numpy()) for m in ms}
            r["vs_v17"] = {m: paired(yy, g[m].to_numpy(), g.v17_pick.to_numpy()) for m in pred}
            r["vs_ql"] = {m: paired(yy, g[m].to_numpy(), g.ql.to_numpy()) for m in pred}
            r["interval80"] = {m: {"coverage": float(np.mean((yy >= g[m + "_lo"]) & (yy <= g[m + "_hi"]))), "width": float(np.mean(g[m + "_hi"] - g[m + "_lo"]))} for m in pred}
            res[kind][split] = r
            print(f"== {kind} {split}: " + "  ".join(f"{m} {r[m]['rmse']:.1f}" for m in ms))
            print("   vs v17: " + "  ".join(f"{m} {p['rmse_diff']:+.1f} bp {p['bootstrap_p']:.3f} wp {p['wilcoxon_p']:.2g}" for m, p in r["vs_v17"].items()))
            print("   80%: " + "  ".join(f"{m} cov {v['coverage']:.2f} w {v['width']:.1f}" for m, v in r["interval80"].items()))
        frames.append(df)
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware() | {"device": "cpu", "model": "TabICLv2 tabicl-regressor-v2-20260212"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v28_tabicl.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
