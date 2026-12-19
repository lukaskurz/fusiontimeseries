"""Experiment thesis_v5_finetuned: base vs finetuned Chronos-2 at 80 steps and at t = 0.

    uv run --no-sync python -m fusiontimeseries.thesis.run_finetuned --model {base,ft,icf_shape} [--smoke]
    uv run --no-sync python -m fusiontimeseries.thesis.run_finetuned --summarize

One model per process (BilinearLoRA keeps its condition embed as a class attribute).
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.benchmarking.few_shot.few_shot_utils import FewShotConfig
from fusiontimeseries.benchmarking.few_shot.presentation import make_concat_forecast_fn
from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline, make_chronos2_pipeline
from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import (
    CTX,
    HORIZON,
    TAIL,
    TGT,
    _device,
    _lin_vectors,
    is_sibling,
    make_example,
    rank,
)
from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.stats import paired, rmse_ci

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "thesis_v5_finetuned"
MODELS = {
    "base": None,
    "ft": (REPO / "outputs/chronos2-bilinear-selftrained-0/lora_weights.pt", 512),
    "icf_shape": (REPO / "outputs/chronos2-bilinear-icl-shape-0/lora_weights.pt", 2048),
    # ft with the base 8192 window: at t = 0 a k = 5 stream is 1330+ points, which the 512 window cuts to ~2 examples.
    "ft_w8192": (REPO / "outputs/chronos2-bilinear-selftrained-0/lora_weights.pt", 8192),
}
SETTINGS = (
    "80step_k0",
    "80step_lin_gamma_k5",
    "t0_lin_gamma_k5",
    "t0_lin_weight_k5",
    "t0_lin_qql_k5",
    "t0_oracle_k5",
)
K = 5


def make_predict(model: str, device: str):
    """Return (predict_for(params) -> PredictFn, checkpoint id)."""
    if MODELS[model] is None:
        predict = chronos2_predict_from_pipeline(make_chronos2_pipeline(device), "mean")
        return (lambda params: predict), "amazon/chronos-2"
    from fusiontimeseries.benchmarking.few_shot.finetuned import (
        checkpoint_id,
        load_finetuned_chronos2,
        raw_param_tensor,
    )
    from fusiontimeseries.lib.conditioning import ConditionRegistry

    path, window = MODELS[model]
    base = chronos2_predict_from_pipeline(load_finetuned_chronos2(path, device, context_window=window), "mean")

    def predict_for(params: dict[str, float]):
        op = raw_param_tensor({"shat": params["shat"], "q": params["q"], "rlt": params["rlt_i"], "rln": params["rln"]})

        def predict(context, prediction_length):
            with ConditionRegistry.patch(op_params=op):
                return base(context, prediction_length)

        return predict

    return predict_for, f"{checkpoint_id(path)} window {window}"


def run(model: str, smoke: bool) -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    device = _device()
    sims = load_simulations("adiabatic")
    feats = {s.name: _lin_vectors(s) for s in sims}
    pool_all = [s for s in sims if s.split == "train" and len(s.qi) >= HORIZON]
    queries = [s for s in sims if s.split in ("test_id", "test_ood") and len(s.qi) >= HORIZON]
    settings = SETTINGS
    if smoke:
        queries = [q for q in queries if q.split == "test_id"][:2] + [q for q in queries if q.split == "test_ood"][:2]
        settings = ("80step_k0", "t0_lin_gamma_k5")
    predict_for, ckpt = make_predict(model, device)
    cfg0 = dict(model_slug=ckpt, model_prediction_length=TGT, relevant_prediction_tail=TAIL, start_context_length=CTX)

    rows, n_calls = [], 0
    for setting in settings:
        for q in queries:
            predict = predict_for(q.params)
            pool = [p for p in pool_all if not is_sibling(p, q)]
            if setting == "80step_k0":
                pred = make_concat_forecast_fn(predict, "shared")(
                    q.qi[:HORIZON].astype(np.float32), [], FewShotConfig(k_shot=0, **cfg0)
                )
                n_calls += 3
            elif setting.startswith("80step_"):
                strategy = setting.removeprefix("80step_").removesuffix(f"_k{K}")
                picked = [pool[i] for i in rank(strategy, q, pool, feats, 0)[:K][::-1]]
                ex = [make_example(p, i) for i, p in enumerate(picked)]
                pred = make_concat_forecast_fn(predict, "shared")(
                    q.qi[:HORIZON].astype(np.float32), ex, FewShotConfig(k_shot=K, normalization="shared", **cfg0)
                )
                n_calls += 3
            else:
                strategy = setting.removeprefix("t0_").removesuffix(f"_k{K}")
                picked = [pool[i] for i in rank(strategy, q, pool, feats, 0)[:K][::-1]]
                pred = forecast_t0(predict, [p.qi[:HORIZON] for p in picked])
                n_calls += 5
            rows.append(
                {
                    "model": model,
                    "setting": setting,
                    "name": q.name,
                    "split": q.split,
                    "qbar": q.qbar,
                    "pred": float(np.mean(pred[-TAIL:])),
                }
            )
        print(f"{model} {setting} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    tag = f"{model}{'_smoke' if smoke else ''}"
    pd.DataFrame(rows).to_csv(DATA_DIR / "results" / f"thesis_v5_finetuned_{tag}.csv", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"runtime_{tag}.json").write_text(
        json.dumps(
            {
                "model": model,
                "checkpoint": ckpt,
                "hardware": hardware() | {"device": device},
                "wall_s": round(wall, 1),
                "cpu_s": round(cpu, 1),
                "mean_cpu_load_cores": round(cpu / wall, 2),
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
                "model_calls": n_calls,
            },
            indent=2,
        )
    )
    print(f"wall {wall:.0f} s, {n_calls} calls")


def summarize() -> None:
    df = pd.concat(pd.read_csv(DATA_DIR / "results" / f"thesis_v5_finetuned_{m}.csv") for m in MODELS)
    v2 = pd.read_csv(DATA_DIR / "results" / "thesis_v2_h1_retrieval_chronos_bolt.csv")
    knn = v2[(v2.k == K) & (v2.strategy == "lin_gamma")].set_index("name").pred_knn
    v1 = pd.read_csv(DATA_DIR / "results" / "thesis_v1_ql_baseline.csv")
    ql = v1[v1.kind == "adiabatic"].set_index("name").pred_ql
    res: dict = {}
    for (split, model, setting), g in df.groupby(["split", "model", "setting"]):
        g = g.sort_values("name")
        y, p = g.qbar.to_numpy(), g.pred.to_numpy()
        r = {
            "rmse": rmse_ci(y, p),
            "vs_knn_gamma": paired(y, p, knn.loc[g.name].to_numpy()),
            "vs_ql": paired(y, p, ql.loc[g.name].to_numpy()),
        }
        if model != "base":
            b = df[(df.model == "base") & (df.setting == setting)].set_index("name").pred.loc[g.name].to_numpy()
            r["vs_base"] = paired(y, p, b)
        res.setdefault(split, {}).setdefault(model, {})[setting] = r
    for split in res:
        y = df[(df.split == split)].drop_duplicates("name").sort_values("name")
        res[split]["references"] = {
            "knn_gamma_k5": rmse_ci(y.qbar.to_numpy(), knn.loc[y.name].to_numpy()),
            "ql": rmse_ci(y.qbar.to_numpy(), ql.loc[y.name].to_numpy()),
        }
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    for split, v in res.items():
        print("==", split, {k: round(x["rmse"], 1) for k, x in v["references"].items()})
        for model, s in v.items():
            if model == "references":
                continue
            for setting, r in s.items():
                a, kq = r["rmse"], r["vs_knn_gamma"]
                vb = r.get("vs_base")
                print(
                    f"  {model:9s} {setting:20s} {a['rmse']:6.1f} [{a['ci_low']:.1f},{a['ci_high']:.1f}]"
                    f" | vs kNN d={kq['rmse_diff']:+.1f} bp={kq['bootstrap_p']:.3f}"
                    + (f" | vs base d={vb['rmse_diff']:+.1f} bp={vb['bootstrap_p']:.3f}" if vb else "")
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize() if a.summarize else run(a.model, a.smoke)
