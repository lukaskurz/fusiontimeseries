"""Experiment thesis_v18_t0_finetune: train and evaluate a Chronos-2 BilinearLoRA on the t = 0 task.

    uv run --no-sync python -m fusiontimeseries.thesis.finetune_t0 train --max-steps 2000
    uv run --no-sync python -m fusiontimeseries.thesis.finetune_t0 eval --checkpoint outputs/thesis-t0-ft-0
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, TAIL, TGT, _device, is_sibling
from fusiontimeseries.thesis.run_regressors import PARAMS, features

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "thesis_v18_t0_finetune"
WINDOW = 2048
P_ZERO = 0.4
OP_ORDER = ("shat", "q", "rlt_i", "rln")  # lib/config.py OP_NAMES order [shat, q, rlt, rln]


def retrieval_space(sims, tr_mask):
    F = features(sims, "adiabatic")
    g = StandardScaler().fit(F["_gamma"][tr_mask])
    pz = StandardScaler().fit(F["params"][tr_mask])
    return np.hstack([g.transform(F["_gamma"]) * np.sqrt(0.5 / 32), pz.transform(F["params"]) * np.sqrt(1 / len(PARAMS["adiabatic"]))])


def neighbours(X, sims, i, pool, n):
    al = [j for j in pool if j != i and not is_sibling(sims[j], sims[i])]
    return [al[j] for j in np.argsort(np.linalg.norm(X[al] - X[i], axis=1), kind="stable")[:n]]


class T0Dataset(torch.utils.data.Dataset):
    def __init__(self, sims, X, queries, pool, mode, n_per_query=50):
        self.sims, self.X, self.queries, self.pool, self.mode = sims, X, queries, pool, mode
        self.n = len(queries) * (n_per_query if mode == "train" else 4)
        self.nn = {i: neighbours(X, sims, i, pool, 8) for i in queries}

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        qi = self.queries[idx % len(self.queries)]
        rng = np.random.default_rng(None if self.mode == "train" else [123, idx])
        if self.mode == "train":
            k = int(rng.choice([3, 5]))
            demos = sorted(rng.choice(8, size=k, replace=False))
        else:
            k, demos = 5, list(range(5))
        demo_idx = [self.nn[qi][d] for d in demos][::-1]  # nearest last
        q = self.sims[qi].qi[:HORIZON].astype(np.float64)
        c = 0 if rng.random() < P_ZERO else int(rng.integers(1, HORIZON - TGT + 1))
        seq = np.concatenate([self.sims[j].qi[:HORIZON] for j in demo_idx]).astype(np.float64)
        mu, sd = seq.mean(), seq.std() or 1.0
        ctx = (np.concatenate([seq, q[:c]]) - mu) / sd
        tgt = (q[c:c + TGT] - mu) / sd
        context = torch.full((WINDOW,), torch.nan)
        mask = torch.zeros(WINDOW)
        context[-len(ctx):] = torch.tensor(ctx, dtype=torch.float32)
        mask[-len(ctx):] = 1.0
        s = self.sims[qi]
        ops = torch.tensor([s.params[p] for p in OP_ORDER], dtype=torch.float32)
        return {"context": context, "context_mask": mask, "future_target": torch.tensor(tgt, dtype=torch.float32),
                "future_target_mask": torch.ones(TGT), "operating_parameters": ops}


def load_data():
    sims = [s for s in load_simulations("adiabatic", with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
    sp = np.array([s.split for s in sims])
    tr = sp == "train"
    X = retrieval_space(sims, tr)
    pool = [i for i in np.where(tr)[0] if len(sims[i].qi) >= HORIZON]
    keys = sorted({tuple(round(sims[i].params[p], 4) for p in OP_ORDER) for i in pool})
    rng = np.random.default_rng(0)
    val_keys = {keys[j] for j in rng.choice(len(keys), size=max(1, len(keys) // 10), replace=False)}
    val = [i for i in pool if tuple(round(sims[i].params[p], 4) for p in OP_ORDER) in val_keys]
    fit = [i for i in pool if i not in set(val)]
    return sims, sp, X, pool, fit, val


def train(args):
    from transformers.training_args import TrainingArguments

    from fusiontimeseries.finetuning.chronos2.train_bilinear import ConditionedTrainer, build_fts_config, build_model
    from fusiontimeseries.loralib.utils import lora_state_dict

    sims, sp, X, pool, fit, val = load_data()
    out = REPO / "outputs" / args.name
    out.mkdir(parents=True, exist_ok=False)
    cfg = build_fts_config(args.device, args.max_steps)
    cfg.context_length, cfg.batch_size, cfg.eval_steps, cfg.prediction_length = WINDOW, args.batch_size, args.eval_steps, TGT
    model = build_model(cfg)
    # demos come only from the fit runs, so validation queries never see their own group
    train_ds, val_ds = T0Dataset(sims, X, fit, fit, "train"), T0Dataset(sims, X, val, fit, "val")
    print(f"fit {len(fit)} runs, val {len(val)} runs, train samples/epoch {len(train_ds)}, val samples {len(val_ds)}", flush=True)
    targs = TrainingArguments(
        output_dir=str(out), per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate, lr_scheduler_type=cfg.lr_scheduler_type, warmup_ratio=0.0, optim="adamw_torch",
        logging_strategy="steps", logging_steps=cfg.eval_steps, report_to="none", max_steps=cfg.max_steps,
        dataloader_num_workers=0, save_only_model=True, prediction_loss_only=True, save_total_limit=2,
        save_strategy="steps", save_steps=cfg.eval_steps, eval_strategy="steps", eval_steps=cfg.eval_steps,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", label_names=["future_target"],
        remove_unused_columns=False, max_grad_norm=cfg.max_grad_norm, seed=42, disable_tqdm=True,
    )
    trainer = ConditionedTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds)
    trainer.num_output_patches = math.ceil(TGT / getattr(model.chronos_config, "output_patch_size", 16))
    t0 = time.perf_counter()
    trainer.train()
    secs = time.perf_counter() - t0
    torch.save(lora_state_dict(model), out / "lora_weights.pt")
    summ = {"train_seconds": secs, "best_metric": trainer.state.best_metric, "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "log_history": trainer.state.log_history, "n_fit": len(fit), "n_val": len(val), "args": vars(args) | {"device": args.device}}
    (out / "train_summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(f"saved {out}/lora_weights.pt, best eval_loss {trainer.state.best_metric}, {secs / 60:.1f} min", flush=True)


def evaluate(args):
    from fusiontimeseries.benchmarking.few_shot.finetuned import load_finetuned_chronos2, raw_param_tensor
    from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline, make_chronos2_pipeline
    from fusiontimeseries.lib.conditioning import ConditionRegistry
    from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
    from fusiontimeseries.thesis.run_ql_baseline import hardware
    from fusiontimeseries.thesis.run_seeded import forecast_seeded
    from fusiontimeseries.thesis.stats import paired, rmse_ci

    t0, c0 = time.perf_counter(), time.process_time()
    dev = _device()
    sims, sp, X, pool, fit, val = load_data()
    base = chronos2_predict_from_pipeline(make_chronos2_pipeline(dev), "mean")
    ft = chronos2_predict_from_pipeline(load_finetuned_chronos2(Path(args.checkpoint) / "lora_weights.pt", dev, context_window=WINDOW), "mean")
    v17 = pd.read_csv(DATA_DIR / "results" / "thesis_v17_honest_pick.csv")
    v17 = v17[v17.kind == "adiabatic"].set_index("name")["gp_resid[params]"]
    rows = []
    for i in np.where(sp != "train")[0]:
        s = sims[i]
        if len(s.qi) < HORIZON:
            continue
        nb = neighbours(X, sims, i, pool, 5)
        ex = [sims[j].qi[:HORIZON] for j in nb[::-1]]
        med = np.median(np.stack(ex), 0)
        op = raw_param_tensor({"shat": s.params["shat"], "q": s.params["q"], "rlt": s.params["rlt_i"], "rln": s.params["rln"]})

        def ftp(ctx, n, op=op):
            with ConditionRegistry.patch(op_params=op):
                return ft(ctx, n)

        preds = {"median5": med, "base_t0": forecast_t0(base, ex), "base_s10": forecast_seeded(base, ex, med[:10]),
                 "ft_t0": forecast_t0(ftp, ex), "ft_s10": forecast_seeded(ftp, ex, med[:10])}
        row = {"name": s.name, "split": s.split, "qbar": s.qbar, "v17_pick": float(v17.get(s.name, np.nan))}
        for m, p in preds.items():
            row[m] = float(np.mean(p[-TAIL:]))
            row[m + "_trace_rmse"] = float(np.sqrt(np.mean((p - s.qi[:HORIZON]) ** 2)))
        rows.append(row)
    df = pd.DataFrame(rows)
    res = {"checkpoint": str(args.checkpoint)}
    for split, g in df.groupby("split"):
        y = g.qbar.to_numpy()
        ms = ["median5", "base_t0", "base_s10", "ft_t0", "ft_s10", "v17_pick"]
        r = {m: rmse_ci(y, g[m].to_numpy()) for m in ms}
        for f in ("ft_t0", "ft_s10"):
            r[f + "_vs"] = {b: paired(y, g[f].to_numpy(), g[b].to_numpy()) for b in ("median5", "base_t0", "base_s10", "v17_pick")}
        r["trace_rmse"] = {m: float(g[m + "_trace_rmse"].mean()) for m in ms[:-1]}
        res[split] = r
        print(f"== {split} (n={len(g)}): " + "  ".join(f"{m} {r[m]['rmse']:.1f}" for m in ms))
        for f in ("ft_t0", "ft_s10"):
            print("   " + f + ": " + "  ".join(f"vs {b} d={p['rmse_diff']:+.1f} bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g}" for b, p in r[f + '_vs'].items()))
        print("   trace RMSE " + "  ".join(f"{m} {v:.1f}" for m, v in r["trace_rmse"].items()))
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime_eval"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    summ = json.loads((Path(args.checkpoint) / "train_summary.json").read_text())
    res["train"] = {k: summ[k] for k in ("train_seconds", "best_metric", "best_model_checkpoint", "n_fit", "n_val", "args")}
    res["hardware"] = hardware() | {"device": dev}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, default=str))
    df.to_csv(DATA_DIR / "results" / "thesis_v18_t0_finetune.csv", index=False)
    print(res["runtime_eval"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--max-steps", type=int, default=2000)
    t.add_argument("--eval-steps", type=int, default=200)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--device", default="mps")
    t.add_argument("--name", default="thesis-t0-ft-0")
    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
