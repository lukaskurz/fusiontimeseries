"""Experiment thesis_v2_h1_retrieval (H1): in-context example retrieval on linear features.

    uv run --no-sync python -m fusiontimeseries.thesis.run_h1_retrieval [--smoke] [--model chronos_bolt]

Reuses the Practical Work rollout (``presentation.make_concat_forecast_fn``, shared
normalization) and model wrappers (``rerun_ksweep.PREDICT_FACTORIES``). Only the data,
the pool, the retrievers and the target are new. Aggregate metrics go to
``results/thesis_v2_h1_retrieval/``; per-run predictions to ``data/ukaea/results/``.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.benchmarking.few_shot.few_shot_utils import FewShotConfig, FewShotExample
from fusiontimeseries.benchmarking.few_shot.presentation import make_concat_forecast_fn
from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import MODEL_SLUGS, PREDICT_FACTORIES
from fusiontimeseries.benchmarking.few_shot.selection import _zscore, estimate_growth_rate
from fusiontimeseries.thesis.data import DATA_DIR, Simulation, load_simulations
from fusiontimeseries.thesis.quasilinear import q_ql_raw
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v2_h1_retrieval"
CTX, TGT, HORIZON, TAIL = 80, 64, 266, 80
SIBLING_PARAMS = ("q", "shat", "rlt_i", "rln")
RANDOM_SEEDS = (0, 1, 2, 3, 4)


# ---------------------------------------------------------------- features


def _lin_vectors(s: Simulation) -> dict[str, np.ndarray | float]:
    gamma = np.nan_to_num(s.lin_gamma, nan=0.0)
    w = np.nan_to_num(s.lin_weight, nan=0.0)
    return {
        "gamma": gamma,
        "logw": np.log(np.clip(w, 1e-6, None)),
        "log_qql": float(np.log(max(q_ql_raw(s), 1e-6))),
    }


def make_example(s: Simulation, idx: int) -> FewShotExample:
    tr = s.qi[:HORIZON].astype(np.float32)
    return FewShotExample(
        trace_id=idx,
        pool_index=idx,
        operating_params={k: s.params[k] for k in SIBLING_PARAMS},
        trace=tr.tolist(),
        context=tr[:CTX].tolist(),
        target=tr[CTX : CTX + TGT].tolist(),
    )


def is_sibling(a: Simulation, b: Simulation) -> bool:
    """Same run, or same four operating parameters (a duplicate simulation)."""
    if a.name == b.name:
        return True
    return all(np.isclose(a.params[k], b.params[k], rtol=1e-4) for k in SIBLING_PARAMS)


# ---------------------------------------------------------------- retrievers
# Each returns pool indices, NEAREST FIRST. Selection reverses so the nearest sits last.


def rank(strategy: str, q: Simulation, pool: list[Simulation], feats: dict, seed: int) -> np.ndarray:
    qctx = q.qi[:CTX]
    if strategy == "random":
        return np.random.default_rng(seed).permutation(len(pool))
    if strategy == "ctx_euclid":
        d = [np.linalg.norm(_zscore(p.qi[:CTX]) - _zscore(qctx)) for p in pool]
    elif strategy == "ctx_growth":
        g = estimate_growth_rate(qctx)
        d = [abs(estimate_growth_rate(p.qi[:CTX]) - g) for p in pool]
    elif strategy == "ctx_level":
        d = [abs(p.qi[:CTX].mean() - qctx.mean()) for p in pool]
    elif strategy == "lin_gamma":
        d = [np.linalg.norm(feats[p.name]["gamma"] - feats[q.name]["gamma"]) for p in pool]
    elif strategy == "lin_weight":
        d = [np.linalg.norm(feats[p.name]["logw"] - feats[q.name]["logw"]) for p in pool]
    elif strategy == "lin_qql":
        d = [abs(feats[p.name]["log_qql"] - feats[q.name]["log_qql"]) for p in pool]
    elif strategy == "oracle":
        d = [abs(p.qbar - q.qbar) for p in pool]
    else:
        raise ValueError(strategy)
    return np.argsort(np.asarray(d), kind="stable")


STRATEGIES = ("random", "ctx_euclid", "ctx_growth", "ctx_level", "lin_gamma", "lin_weight", "lin_qql", "oracle")


# ---------------------------------------------------------------- run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chronos_bolt", choices=list(PREDICT_FACTORIES))
    ap.add_argument("--point-stat", default="mean")
    ap.add_argument("--ks", default="5,10")
    ap.add_argument("--smoke", action="store_true", help="3 queries per split, k=5, 2 strategies")
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]

    t0, c0 = time.perf_counter(), time.process_time()
    sims = load_simulations("adiabatic")
    feats = {s.name: _lin_vectors(s) for s in sims}
    pool_all = [s for s in sims if s.split == "train" and len(s.qi) >= CTX + TGT]
    queries = [s for s in sims if s.split in ("test_id", "test_ood") and len(s.qi) >= HORIZON]
    strategies = STRATEGIES
    if args.smoke:
        queries = [q for q in queries if q.split == "test_id"][:3] + [q for q in queries if q.split == "test_ood"][:3]
        ks, strategies = [5], ("random", "lin_qql")

    predict = PREDICT_FACTORIES[args.model](device=_device(), point_stat=args.point_stat)
    forecast = make_concat_forecast_fn(predict, normalization="shared")

    rows = []
    n_calls = 0
    for k in ks:
        cfg = FewShotConfig(
            model_slug=MODEL_SLUGS[args.model],
            model_prediction_length=TGT,
            relevant_prediction_tail=TAIL,
            start_context_length=CTX,
            k_shot=k,
            normalization="shared",
        )
        for strategy in strategies:
            seeds = RANDOM_SEEDS if strategy == "random" else (0,)
            for seed in seeds:
                for q in queries:
                    pool = [p for p in pool_all if not is_sibling(p, q)]
                    order = rank(strategy, q, pool, feats, seed)[:k]
                    picked = [pool[i] for i in order[::-1]]  # nearest last
                    examples = [make_example(p, i) for i, p in enumerate(picked)]
                    pred = forecast(q.qi[:HORIZON].astype(np.float32), examples, cfg)
                    n_calls += int(np.ceil((HORIZON - CTX) / TGT))
                    rows.append(
                        {
                            "k": k,
                            "strategy": strategy,
                            "seed": seed,
                            "name": q.name,
                            "split": q.split,
                            "qbar": q.qbar,
                            "pred_tsfm": float(np.mean(pred[-TAIL:])),
                            "pred_knn": float(np.mean([p.qbar for p in picked])),
                            "picked": ";".join(p.name for p in picked),
                        }
                    )
            print(f"k={k} {strategy:10s} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    out = {
        "experiment": "thesis_v2_h1_retrieval" + ("_smoke" if args.smoke else ""),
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
        "results": summarize(df),
    }
    tag = "smoke" if args.smoke else args.model
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"metrics_{tag}.json").write_text(json.dumps(out, indent=2))
    (DATA_DIR / "results").mkdir(exist_ok=True)
    df.to_csv(DATA_DIR / "results" / f"thesis_v2_h1_retrieval_{tag}.csv", index=False)
    print(json.dumps(out["runtime"]))


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def summarize(df: pd.DataFrame) -> dict:
    """RMSE with CI per (k, strategy, split, predictor); random is averaged over seeds per run."""
    res: dict = {}
    agg = df.groupby(["k", "strategy", "split", "name"], as_index=False)[["qbar", "pred_tsfm", "pred_knn"]].mean()
    for (k, split), g in agg.groupby(["k", "split"]):
        key = f"k{k}/{split}"
        res[key] = {}
        by = {s: gg.sort_values("name") for s, gg in g.groupby("strategy")}
        for s, gg in by.items():
            res[key][s] = {p: rmse_ci(gg.qbar.to_numpy(), gg[p].to_numpy()) for p in ("pred_tsfm", "pred_knn")}
        legit_ctx = [s for s in ("ctx_euclid", "ctx_growth", "ctx_level") if s in by]
        for s in [s for s in by if s.startswith("lin_")]:
            comps = {}
            for ref in legit_ctx + (["random"] if "random" in by else []):
                for p in ("pred_tsfm", "pred_knn"):
                    comps[f"{p}_vs_{ref}"] = paired(by[s].qbar.to_numpy(), by[s][p].to_numpy(), by[ref][p].to_numpy())
            res[key][s]["paired"] = comps
    return res


if __name__ == "__main__":
    main()
