"""Experiment thesis_v4_anchor: t = 0 TSFM with examples rescaled to a cheap level estimate.

    uv run --no-sync python -m fusiontimeseries.thesis.run_anchor [--smoke]

Tests whether the TSFM adds anything beyond the level: compared, paired per run, with the
anchor alone (kNN mean Q-bar of the retrieved runs, or C * Q_QL).
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import PREDICT_FACTORIES
from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, TAIL, TGT, _device, _lin_vectors, is_sibling, rank
from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v4_anchor"
STRATEGIES = ("lin_gamma", "lin_weight", "lin_qql")
ANCHORS = ("knn", "ql")
MIN_Q = 1.0


def rescale(trace: np.ndarray, qbar: float, anchor: float) -> np.ndarray:
    """Scale a pool trace so its saturated level becomes the anchor."""
    return trace * (anchor / qbar) if qbar >= MIN_Q else trace


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos_bolt", choices=list(PREDICT_FACTORIES))
    ap.add_argument("--point-stat", default="mean")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--scale-by", default="qbar", choices=["qbar", "tail"], help="example level to map onto the anchor: its Q-bar, or the mean of its visible last 80 points")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0, c0 = time.perf_counter(), time.process_time()
    sims = load_simulations("adiabatic")
    feats = {s.name: _lin_vectors(s) for s in sims}
    ql = pd.read_csv(DATA_DIR / "results" / "thesis_v1_ql_baseline.csv")
    ql = ql[ql.kind == "adiabatic"].set_index("name").pred_ql
    pool_all = [s for s in sims if s.split == "train" and len(s.qi) >= HORIZON]
    queries = [s for s in sims if s.split in ("test_id", "test_ood") and len(s.qi) >= HORIZON]
    strategies, anchors = STRATEGIES, ANCHORS
    if args.smoke:
        queries = [q for q in queries if q.split == "test_id"][:3] + [q for q in queries if q.split == "test_ood"][:3]
        strategies, anchors = ("lin_gamma",), ("knn",)
    predict = PREDICT_FACTORIES[args.model](device=_device(), point_stat=args.point_stat)

    rows, n_calls = [], 0
    for strategy in strategies:
        for q in queries:
            pool = [p for p in pool_all if not is_sibling(p, q)]
            picked = [pool[i] for i in rank(strategy, q, pool, feats, 0)[: args.k][::-1]]
            a_vals = {"knn": float(np.mean([p.qbar for p in picked])), "ql": float(ql.loc[q.name])}
            for anchor in anchors:
                a = a_vals[anchor]
                if a < MIN_Q:  # stable run predicted: nothing to rescale to, keep the anchor
                    pred_scaled = a
                else:
                    pred = forecast_t0(predict, [rescale(p.qi[:HORIZON], p.qbar if args.scale_by == "qbar" else float(p.qi[HORIZON - TAIL : HORIZON].mean()), a) for p in picked])
                    pred_scaled = float(np.mean(pred[-TAIL:]))
                    n_calls += int(np.ceil(HORIZON / TGT))
                rows.append(
                    {
                        "strategy": strategy,
                        "anchor": anchor,
                        "name": q.name,
                        "split": q.split,
                        "qbar": q.qbar,
                        "anchor_value": a,
                        "pred_scaled": pred_scaled,
                    }
                )
        print(f"{strategy} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    v3 = pd.read_csv(DATA_DIR / "results" / f"thesis_v3_h2_t0_{args.model}.csv")
    v3 = v3[v3.k == args.k].groupby(["strategy", "name"]).pred_t0.mean()
    df["pred_t0_plain"] = [v3.get((s, n), np.nan) for s, n in zip(df.strategy, df.name)]
    df["pred_blend"] = (df.pred_t0_plain + df.anchor_value) / 2

    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    tag = "smoke" if args.smoke else args.model + ("" if args.scale_by == "qbar" else "_scaletail")
    out = {
        "experiment": "thesis_v4_anchor" + ("_smoke" if args.smoke else ""),
        "model": args.model,
        "k": args.k,
        "scale_by": args.scale_by,
        "hardware": hardware() | {"device": _device()},
        "runtime": {
            "wall_s": round(wall, 1),
            "cpu_s": round(cpu, 1),
            "mean_cpu_load_cores": round(cpu / wall, 2),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
            "model_calls": n_calls,
        },
        "results": summarize(df),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"metrics_{tag}.json").write_text(json.dumps(out, indent=2))
    df.to_csv(DATA_DIR / "results" / f"thesis_v4_anchor_{tag}.csv", index=False)
    print(json.dumps(out["runtime"]))


def summarize(df: pd.DataFrame) -> dict:
    res: dict = {}
    for (split, strategy, anchor), g in df.groupby(["split", "strategy", "anchor"]):
        g = g.sort_values("name")
        y = g.qbar.to_numpy()
        r = {
            "anchor_only": rmse_ci(y, g.anchor_value.to_numpy()),
            "scaled": rmse_ci(y, g.pred_scaled.to_numpy()),
            "scaled_vs_anchor": paired(y, g.pred_scaled.to_numpy(), g.anchor_value.to_numpy()),
        }
        if g.pred_blend.notna().all():
            r["blend"] = rmse_ci(y, g.pred_blend.to_numpy())
            r["blend_vs_anchor"] = paired(y, g.pred_blend.to_numpy(), g.anchor_value.to_numpy())
        res.setdefault(split, {}).setdefault(strategy, {})[anchor] = r
    return res


if __name__ == "__main__":
    main()
