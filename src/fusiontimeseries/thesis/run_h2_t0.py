"""Experiment thesis_v3_h2_t0 (H2): Q-bar from t = 0, retrieved full traces as the only context.

    uv run --no-sync python -m fusiontimeseries.thesis.run_h2_t0 [--smoke]

The query contributes no data: the model sees the k retrieved traces (nearest last) and
forecasts the next 266 points as one more run. Compared, paired per run, with the 80-step
TSFM and the kNN mean of thesis_v2 and with C * Q_QL of thesis_v1.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import PREDICT_FACTORIES
from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import (
    CTX,
    HORIZON,
    RANDOM_SEEDS,
    TAIL,
    TGT,
    _device,
    _lin_vectors,
    is_sibling,
    rank,
)
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v3_h2_t0"
STRATEGIES = ("random", "lin_gamma", "lin_weight", "lin_qql", "oracle")


def forecast_t0(predict, examples: list[np.ndarray], horizon: int = HORIZON) -> np.ndarray:
    """Forecast a whole trace from the concatenated example traces alone."""
    seq = np.concatenate(examples).astype(np.float64)
    scaler = StandardScaler().fit(seq.reshape(-1, 1))
    seq_n = scaler.transform(seq.reshape(-1, 1)).ravel()
    out: list[np.ndarray] = []
    while sum(len(o) for o in out) < horizon:
        ctx = np.concatenate([seq_n, *out]).astype(np.float32)
        out.append(np.asarray(predict(ctx, TGT), dtype=np.float64).ravel())
    pred_n = np.concatenate(out)[:horizon]
    return scaler.inverse_transform(pred_n.reshape(-1, 1)).ravel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos_bolt", choices=list(PREDICT_FACTORIES))
    ap.add_argument("--point-stat", default="mean")
    ap.add_argument("--ks", default="3,5")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]

    t0, c0 = time.perf_counter(), time.process_time()
    sims = load_simulations("adiabatic")
    feats = {s.name: _lin_vectors(s) for s in sims}
    pool_all = [s for s in sims if s.split == "train" and len(s.qi) >= HORIZON]
    queries = [s for s in sims if s.split in ("test_id", "test_ood") and len(s.qi) >= HORIZON]
    strategies = STRATEGIES
    if args.smoke:
        queries = [q for q in queries if q.split == "test_id"][:3] + [q for q in queries if q.split == "test_ood"][:3]
        ks, strategies = [5], ("lin_gamma",)
    predict = PREDICT_FACTORIES[args.model](device=_device(), point_stat=args.point_stat)

    rows, n_calls = [], 0
    for k in ks:
        for strategy in strategies:
            for seed in RANDOM_SEEDS if strategy == "random" else (0,):
                for q in queries:
                    pool = [p for p in pool_all if not is_sibling(p, q)]
                    picked = [pool[i] for i in rank(strategy, q, pool, feats, seed)[:k][::-1]]
                    pred = forecast_t0(predict, [p.qi[:HORIZON] for p in picked])
                    n_calls += int(np.ceil(HORIZON / TGT))
                    rows.append(
                        {
                            "k": k,
                            "strategy": strategy,
                            "seed": seed,
                            "name": q.name,
                            "split": q.split,
                            "qbar": q.qbar,
                            "pred_t0": float(np.mean(pred[-TAIL:])),
                            "pred_knn": float(np.mean([p.qbar for p in picked])),
                            "picked": ";".join(p.name for p in picked),
                        }
                    )
            print(f"k={k} {strategy:10s} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    tag = "smoke" if args.smoke else args.model
    out = {
        "experiment": "thesis_v3_h2_t0" + ("_smoke" if args.smoke else ""),
        "model": args.model,
        "point_stat": args.point_stat,
        "hardware": hardware() | {"device": _device()},
        "runtime": {
            "wall_s": round(wall, 1),
            "cpu_s": round(cpu, 1),
            "mean_cpu_load_cores": round(cpu / wall, 2),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
            "model_calls": n_calls,
        },
        "results": summarize(df, args.model),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"metrics_{tag}.json").write_text(json.dumps(out, indent=2))
    (DATA_DIR / "results").mkdir(exist_ok=True)
    df.to_csv(DATA_DIR / "results" / f"thesis_v3_h2_t0_{tag}.csv", index=False)
    print(json.dumps(out["runtime"]))


def summarize(df: pd.DataFrame, model: str) -> dict:
    """RMSE per (k, strategy, split); paired comparisons against the thesis_v1/v2 references."""
    v2 = pd.read_csv(DATA_DIR / "results" / f"thesis_v2_h1_retrieval_{model}.csv")
    v2 = v2.groupby(["k", "strategy", "name"], as_index=False)[["pred_tsfm", "pred_knn"]].mean()
    v1 = pd.read_csv(DATA_DIR / "results" / "thesis_v1_ql_baseline.csv")
    v1 = v1[v1.kind == "adiabatic"].set_index("name")
    agg = df.groupby(["k", "strategy", "split", "name"], as_index=False)[["qbar", "pred_t0", "pred_knn"]].mean()
    res: dict = {}
    for (k, split, strategy), g in agg.groupby(["k", "split", "strategy"]):
        g = g.sort_values("name")
        y = g.qbar.to_numpy()
        r = {"t0_tsfm": rmse_ci(y, g.pred_t0.to_numpy()), "t0_knn": rmse_ci(y, g.pred_knn.to_numpy())}
        ref80 = v2[(v2.k == 5) & (v2.strategy == strategy)].set_index("name")
        if len(ref80):
            ref80 = ref80.loc[g.name]
            r["vs_80step_tsfm_same_retriever"] = paired(y, g.pred_t0.to_numpy(), ref80.pred_tsfm.to_numpy())
            r["knn_vs_80step_tsfm_same_retriever"] = paired(y, g.pred_knn.to_numpy(), ref80.pred_tsfm.to_numpy())
        ql = v1.loc[g.name].pred_ql.to_numpy()
        r["vs_ql"] = paired(y, g.pred_t0.to_numpy(), ql)
        r["knn_vs_ql"] = paired(y, g.pred_knn.to_numpy(), ql)
        res.setdefault(f"k{k}/{split}", {})[strategy] = r
    return res


if __name__ == "__main__":
    main()
