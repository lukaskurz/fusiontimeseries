"""Experiment thesis_v21_data_efficiency: test RMSE vs fraction of train simulations.

    uv run --no-sync python -m fusiontimeseries.thesis.run_data_efficiency
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations, summary
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_honest_pick import fit_predict
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import features

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v21_data_efficiency"
FRACS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
SEEDS = range(10)
PICK = {"adiabatic": "gp_resid[params]", "kinetic": "rule_boost"}
MODELS = ("boost[params+lin]", "gp[params+lin]", "ql")


def main() -> None:
    t0 = time.perf_counter()
    rows = []
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        F = features(sims, kind)
        tab = summary(kind)
        y = np.array([s.qbar for s in sims])
        sp = np.array([s.split for s in sims])
        tri, tei = np.where(sp == "train")[0], np.where(sp != "train")[0]
        spec = []
        for s in sims:
            v = tab.loc[s.name, "Qi_ky"] if s.name in tab.index else None
            spec.append(None if v is None or np.all(pd.isna(v)) else v)
        raw = np.array([q_ql_raw(s) for s in sims])
        keys = np.array([hash(tuple(np.round(F["params"][i], 4))) for i in tri])
        groups = np.unique(keys)
        for frac in FRACS:
            for seed in SEEDS if frac < 1 else [0]:
                rng = np.random.default_rng(seed)
                g = rng.choice(groups, size=max(2, int(round(frac * len(groups)))), replace=False)
                fit_idx = tri[np.isin(keys, g)]
                ql = fit_scale(raw[fit_idx], y[fit_idx]) * raw
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for m in (PICK[kind],) + MODELS:
                        try:
                            p = fit_predict(m, F, y, ql, spec, sims, fit_idx, tei)
                        except Exception as e:  # tiny subsets can break a fit
                            print(f"   {kind} {frac} {seed} {m}: {e}")
                            continue
                        for split in ("test_id", "test_ood"):
                            msk = sp[tei] == split
                            rows.append({"kind": kind, "frac": frac, "seed": seed, "n_train": len(fit_idx), "model": "pick" if m == PICK[kind] else m,
                                         "split": split, "rmse": float(np.sqrt(np.mean((p[msk] - y[tei][msk]) ** 2)))})
            print(f"{kind} frac {frac} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "results" / "thesis_v21_data_efficiency.csv", index=False)
    agg = df.groupby(["kind", "split", "model", "frac"]).agg(n_train=("n_train", "mean"), mean=("rmse", "mean"),
                                                               p10=("rmse", lambda v: np.percentile(v, 10)), p90=("rmse", lambda v: np.percentile(v, 90))).reset_index()
    res = {"table": agg.round(2).to_dict(orient="records")}
    wins = {}
    for (kind, split), g in df.groupby(["kind", "split"]):
        piv = g.pivot_table(index=["frac", "seed"], columns="model", values="rmse")
        w = (piv["pick"] < piv["ql"]).groupby("frac").mean()
        ok = [f for f in FRACS if w.get(f, 0) >= 0.9]
        wins[f"{kind}/{split}"] = {"win_rate_vs_ql": w.round(2).to_dict(), "smallest_frac_9of10": min(ok) if ok else None}
        print(f"== {kind} {split}")
        print(agg[(agg.kind == kind) & (agg.split == split)].pivot(index="frac", columns="model", values="mean").round(1).to_string())
        print("   pick beats QL in share of subsets:", w.round(2).to_dict())
    res["wins"] = wins
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
