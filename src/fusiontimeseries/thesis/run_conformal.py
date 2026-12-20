"""Experiment thesis_v22_conformal: split-conformal intervals for the thesis_v17 picks.

    uv run --no-sync python -m fusiontimeseries.thesis.run_conformal
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations, summary
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_honest_pick import fit_predict
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import features

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v22_conformal"
PICK = {"adiabatic": "gp_resid[params]", "kinetic": "rule_boost"}
ALPHAS = (0.2, 0.1)


def cq(r: np.ndarray, a: float) -> float:
    n = len(r)
    return float(np.sort(r)[min(n - 1, int(np.ceil((n + 1) * (1 - a))) - 1)])


def main() -> None:
    t0 = time.perf_counter()
    res, frames = {}, []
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
        groups = np.array([hash(tuple(np.round(F["params"][i], 4))) for i in tri])
        oof = np.zeros(len(sims))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for a, b in GroupKFold(5).split(tri, groups=groups):
                ql = fit_scale(raw[tri[a]], y[tri[a]]) * raw
                oof[tri[b]] = fit_predict(PICK[kind], F, y, ql, spec, sims, tri[a], tri[b])
            ql = fit_scale(raw[tri], y[tri]) * raw
            pred = fit_predict(PICK[kind], F, y, ql, spec, sims, tri, tei)
        ly, lo = np.log1p(np.clip(y, 0, None)), np.log1p(np.clip(oof, 0, None))
        r_log, r_abs = np.abs(ly[tri] - lo[tri]), np.abs(y[tri] - oof[tri])
        res[kind] = {"pick": PICK[kind]}
        lp = np.log1p(np.clip(pred, 0, None))
        for a in ALPHAS:
            iv = {"log": (np.expm1(lp - cq(r_log, a)), np.expm1(lp + cq(r_log, a))), "abs": (pred - cq(r_abs, a), pred + cq(r_abs, a))}
            for split in ("test_id", "test_ood"):
                m = sp[tei] == split
                yt = y[tei][m]
                for name, (lo_, hi_) in iv.items():
                    lo_, hi_ = lo_[m], hi_[m]
                    cov = float(np.mean((yt >= lo_) & (yt <= hi_)))
                    score = float(np.mean((hi_ - lo_) + 2 / a * (lo_ - yt) * (yt < lo_) + 2 / a * (yt - hi_) * (yt > hi_)))
                    res[kind].setdefault(split, {})[f"{name}_{int(100 * (1 - a))}"] = {"coverage": cov, "width": float(np.mean(hi_ - lo_)), "interval_score": score}
            res[kind]["train_oof_coverage_check"] = {f"log_{int(100 * (1 - a))}": float(np.mean(r_log <= cq(r_log, a))) for a in ALPHAS}
        for split in ("test_id", "test_ood"):
            print(f"== {kind} {split}: " + "  ".join(f"{k} cov {v['coverage']:.2f} width {v['width']:.1f} IS {v['interval_score']:.1f}" for k, v in res[kind][split].items()))
        frames.append(pd.DataFrame({"kind": kind, "name": [sims[i].name for i in tei], "split": sp[tei], "qbar": y[tei], "pred": pred}))
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v22_conformal.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
