"""Experiment thesis_v27_pysr: symbolic regression of log(Q-bar / C*Q_QL).

    uv run --no-sync --with pysr python -m fusiontimeseries.thesis.run_pysr [--smoke]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v27_pysr"
PICK = {"adiabatic": "gp_resid[params]", "kinetic": "rule_boost"}
EXTRA = {"adiabatic": [], "kinetic": ["rlt_e", "te_ti", "eps"]}


def summaries(s):
    ky = np.asarray(s.lin_ky, float)
    g = np.clip(np.nan_to_num(np.asarray(s.lin_gamma, float)), 0, None)
    m = ky > 0
    ky, g = ky[m], g[m]
    if g.max() <= 0:
        return np.log(1e-4), 0.0, 0.0
    kpk = ky[int(np.argmax(g / ky))]
    mu = np.sum(g * ky) / g.sum()
    return float(np.log(g.max())), float(kpk), float(np.sqrt(np.sum(g * (ky - mu) ** 2) / g.sum()))


def table(sims, kind, raw):
    cols = ["q", "shat", "rlt_i", "rln"] + EXTRA[kind]
    rows = []
    for s, r in zip(sims, raw):
        lg, kpk, wid = summaries(s)
        rows.append([s.params[c] for c in cols] + [lg, kpk, wid, np.log(max(r, 1e-8))])
    return np.array(rows), cols + ["log_gmax", "ky_peak", "ky_width", "log_qql"]


def main() -> None:
    from pysr import PySRRegressor

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    res, frames = {}, []
    v17 = pd.read_csv(DATA_DIR / "results" / "thesis_v17_honest_pick.csv")
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        y = np.array([s.qbar for s in sims])
        sp = np.array([s.split for s in sims])
        raw = np.array([q_ql_raw(s) for s in sims])
        tr = sp == "train"
        C = fit_scale(raw[tr], y[tr])
        X, names = table(sims, kind, raw)
        fit = tr & (y > 1) & (raw > 0)
        target = np.log(y[fit] / (C * raw[fit]))
        model = PySRRegressor(
            niterations=5 if args.smoke else 100000, timeout_in_seconds=60 if args.smoke else 1500,
            binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "square"],
            maxsize=25, populations=15, random_state=0, deterministic=True, parallelism="serial",
            progress=False, verbosity=0, temp_equation_file=True,
        )
        tf = time.perf_counter()
        model.fit(X[fit], target, variable_names=names)
        fit_s = time.perf_counter() - tf
        eqs = model.equations_
        best_idx = int(model.equations_.index[model.equations_.equation == model.sympy().__str__()].tolist()[0]) if False else None
        te = ~tr
        ql = C * raw
        out = {"C": float(C), "fit_seconds": round(fit_s, 1), "n_fit": int(fit.sum()), "front": []}
        preds = {}
        for i, row in eqs.iterrows():
            f = model.predict(X[te], index=i)
            p = np.where(raw[te] > 0, ql[te] * np.exp(np.clip(f, -10, 10)), 0.0)
            out["front"].append({"complexity": int(row.complexity), "train_loss": float(row.loss), "equation": str(row.equation),
                                 "test": {sp_: float(np.sqrt(np.mean((p[sp[te] == sp_] - y[te][sp[te] == sp_]) ** 2))) for sp_ in ("test_id", "test_ood")}})
            preds[i] = p
        best = int(eqs.index[eqs.equation == model.get_best().equation][0])
        small = eqs[eqs.complexity <= 10]
        small_i = int(small.loss.idxmin())
        out["best"] = {"index": best, "equation": str(eqs.loc[best, "equation"]), "complexity": int(eqs.loc[best, "complexity"])}
        out["best_le10"] = {"index": small_i, "equation": str(eqs.loc[small_i, "equation"]), "complexity": int(eqs.loc[small_i, "complexity"])}
        df = pd.DataFrame({"kind": kind, "name": [s.name for s in np.array(sims, dtype=object)[te]], "split": sp[te], "qbar": y[te],
                           "ql": ql[te], "pysr_best": preds[best], "pysr_le10": preds[small_i]})
        df["v17_pick"] = df.name.map(v17[v17.kind == kind].set_index("name")[PICK[kind]])
        for split, g in df.groupby("split"):
            yy = g.qbar.to_numpy()
            r = {m: rmse_ci(yy, g[m].to_numpy()) for m in ("ql", "pysr_best", "pysr_le10", "v17_pick")}
            r["vs_ql"] = {m: paired(yy, g[m].to_numpy(), g.ql.to_numpy()) for m in ("pysr_best", "pysr_le10")}
            r["vs_v17"] = {m: paired(yy, g[m].to_numpy(), g.v17_pick.to_numpy()) for m in ("pysr_best", "pysr_le10")}
            out[split] = r
            print(f"== {kind} {split}: " + "  ".join(f"{m} {r[m]['rmse']:.1f}" for m in ("ql", "pysr_best", "pysr_le10", "v17_pick")))
            for comp in ("vs_ql", "vs_v17"):
                print(f"   {comp}: " + "  ".join(f"{m} {p['rmse_diff']:+.1f} bp {p['bootstrap_p']:.3f} wp {p['wilcoxon_p']:.2g}" for m, p in r[comp].items()))
        print(f"   best (c={out['best']['complexity']}): {out['best']['equation']}\n   best<=10 (c={out['best_le10']['complexity']}): {out['best_le10']['equation']}  [fit {fit_s:.0f} s]", flush=True)
        res[kind] = out
        frames.append(df)
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware()
    if not args.smoke:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
        pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v27_pysr.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
