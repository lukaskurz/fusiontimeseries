"""Experiment thesis_v8_regressor_retrieval: t = 0 Chronos-2 with examples near a regressor's Q-bar.

    uv run --no-sync python -m fusiontimeseries.thesis.run_regressor_retrieval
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
from sklearn.model_selection import KFold, cross_val_predict

from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline, make_chronos2_pipeline
from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, TAIL, _device, is_sibling
from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import SEED, features, models
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v8_regressor_retrieval"
K = 5


def pick_regressor(F: dict, y: np.ndarray) -> tuple[str, str, dict]:
    """Choose (model, feature set) by 5-fold CV RMSE on train (Q-bar scale)."""
    cv = KFold(5, shuffle=True, random_state=SEED)
    scores = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fs in ("params", "lin", "params+lin"):
            for name, m in models().items():
                p = np.expm1(cross_val_predict(clone(m), F[fs], np.log1p(np.clip(y, 0, None)), cv=cv))
                scores[f"{name}[{fs}]"] = float(np.sqrt(np.mean((p - y) ** 2)))
    best = min(scores, key=scores.get)
    name, fs = best.split("[")
    return name, fs.rstrip("]"), scores


def run_kind(kind: str, predict, force: str | None = None) -> tuple[dict, pd.DataFrame, int]:
    sims = load_simulations(kind, with_trace_only=False)
    sims = [s for s in sims if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
    F = features(sims, kind)
    y = np.array([s.qbar for s in sims])
    sp = np.array([s.split for s in sims])
    tr = sp == "train"
    if force:  # post-hoc run with a fixed regressor, e.g. "boost[params+lin]"
        name, fs = force.rstrip("]").split("[")
        cv_scores = {force: float("nan")}
    else:
        name, fs, cv_scores = pick_regressor({k: v[tr] for k, v in F.items()}, y[tr])
    print(f"{kind}: CV picks {name}[{fs}] ({cv_scores[f'{name}[{fs}]']:.1f})", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = models()[name].fit(F[fs][tr], np.log1p(np.clip(y[tr], 0, None)))
        reg = np.expm1(m.predict(F[fs]))

    pool = [i for i in np.where(tr)[0] if len(sims[i].qi) >= HORIZON]
    rows, calls = [], 0
    for i in np.where(~tr)[0]:
        q = sims[i]
        al = [j for j in pool if not is_sibling(sims[j], q)]
        lq = np.log(np.clip(y[al], 1e-6, None))
        out = {"name": q.name, "split": sp[i], "qbar": y[i], "regressor": float(reg[i])}
        for col, level in (("tsfm_regressor_level", reg[i]), ("tsfm_oracle", y[i])):
            order = np.argsort(np.abs(lq - np.log(max(level, 1e-6))), kind="stable")[:K]
            picked = [sims[al[j]] for j in order[::-1]]
            out[col] = float(np.mean(forecast_t0(predict, [p.qi[:HORIZON] for p in picked])[-TAIL:]))
            out[col.replace("tsfm", "knn")] = float(np.mean([p.qbar for p in picked]))
            calls += 5
        rows.append(out)
    df = pd.DataFrame(rows)
    res = {"regressor": f"{name}[{fs}]", "cv_rmse_train": cv_scores}
    for split, g in df.groupby("split"):
        yy = g.qbar.to_numpy()
        res[split] = {
            c: rmse_ci(yy, g[c].to_numpy()) | {"vs_regressor": paired(yy, g[c].to_numpy(), g.regressor.to_numpy())}
            for c in df.columns
            if c not in ("name", "split", "qbar")
        }
    df["kind"] = kind
    return res, df, calls


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="adiabatic,kinetic")
    ap.add_argument("--force", default=None, help='fixed regressor, e.g. "boost[params+lin]" (post hoc)')
    args = ap.parse_args()
    t0, c0 = time.perf_counter(), time.process_time()
    predict = chronos2_predict_from_pipeline(make_chronos2_pipeline(_device()), "mean")
    out, frames, calls = {}, [], 0
    for kind in args.kinds.split(","):
        out[kind], df, n = run_kind(kind, predict, args.force)
        frames.append(df)
        calls += n
        for split in ("test_id", "test_ood"):  # noqa
            print(f"== {kind} {split}  (regressor {out[kind]['regressor']})")
            for c, v in out[kind][split].items():
                p = v["vs_regressor"]
                print(f"  {c:22s} {v['rmse']:6.1f} [{v['ci_low']:.1f},{v['ci_high']:.1f}]  vs regressor d={p['rmse_diff']:+.1f} [{p['diff_ci_low']:.1f},{p['diff_ci_high']:.1f}] bp={p['bootstrap_p']:.3f}")
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    out["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1), "model_calls": calls}
    out["hardware"] = hardware() | {"device": _device()}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if not args.force else "_forced_" + args.force.replace("[", "_").replace("]", "").replace("+", "")
    (OUT / f"metrics{tag}.json").write_text(json.dumps(out, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / f"thesis_v8_regressor_retrieval{tag}.csv", index=False)
    print(out["runtime"])


if __name__ == "__main__":
    main()
