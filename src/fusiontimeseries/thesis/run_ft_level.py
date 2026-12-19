"""Experiment thesis_v19_ft_level: finetuned t = 0 Chronos-2 with examples at the v17 regressor level.

    uv run --no-sync python -m fusiontimeseries.thesis.run_ft_level
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.thesis.data import DATA_DIR
from fusiontimeseries.thesis.finetune_t0 import REPO, WINDOW, load_data
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, TAIL, _device, is_sibling

OUT = REPO / "results" / "thesis_v19_ft_level"
CKPT = REPO / "outputs" / "thesis-t0-ft-0" / "lora_weights.pt"


def main() -> None:
    from fusiontimeseries.benchmarking.few_shot.finetuned import load_finetuned_chronos2, raw_param_tensor
    from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline, make_chronos2_pipeline
    from fusiontimeseries.lib.conditioning import ConditionRegistry
    from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
    from fusiontimeseries.thesis.run_ql_baseline import hardware
    from fusiontimeseries.thesis.stats import paired, rmse_ci

    t0 = time.perf_counter()
    dev = _device()
    sims, sp, X, pool, fit, val = load_data()
    base = chronos2_predict_from_pipeline(make_chronos2_pipeline(dev), "mean")
    ft = chronos2_predict_from_pipeline(load_finetuned_chronos2(CKPT, dev, context_window=WINDOW), "mean")
    v17 = pd.read_csv(DATA_DIR / "results" / "thesis_v17_honest_pick.csv")
    v17 = v17[v17.kind == "adiabatic"].set_index("name")["gp_resid[params]"]
    qb = np.array([s.qbar for s in sims])
    rows = []
    for i in np.where(sp != "train")[0]:
        s = sims[i]
        if len(s.qi) < HORIZON or s.name not in v17.index:
            continue
        lvl = max(float(v17[s.name]), 1e-3)
        al = [j for j in pool if not is_sibling(sims[j], s)]
        order = np.argsort(np.abs(np.log(np.clip(qb[al], 1e-3, None)) - np.log(lvl)), kind="stable")[:5]
        ex = [sims[al[j]].qi[:HORIZON] for j in order[::-1]]
        op = raw_param_tensor({"shat": s.params["shat"], "q": s.params["q"], "rlt": s.params["rlt_i"], "rln": s.params["rln"]})

        def ftp(ctx, n, op=op):
            with ConditionRegistry.patch(op_params=op):
                return ft(ctx, n)

        rows.append({"name": s.name, "split": s.split, "qbar": s.qbar, "v17_pick": lvl,
                     "tails5": float(np.mean([e[-TAIL:].mean() for e in ex])),
                     "base_t0": float(np.mean(forecast_t0(base, ex)[-TAIL:])), "ft_t0": float(np.mean(forecast_t0(ftp, ex)[-TAIL:]))})
    df = pd.DataFrame(rows)
    res = {}
    for split, g in df.groupby("split"):
        y = g.qbar.to_numpy()
        ms = ["v17_pick", "tails5", "base_t0", "ft_t0"]
        r = {m: rmse_ci(y, g[m].to_numpy()) for m in ms}
        r["vs_v17"] = {m: paired(y, g[m].to_numpy(), g.v17_pick.to_numpy()) for m in ms[1:]}
        res[split] = r
        print(f"== {split} (n={len(g)}): " + "  ".join(f"{m} {r[m]['rmse']:.1f}" for m in ms))
        print("   " + "  ".join(f"{m} vs v17 d={p['rmse_diff']:+.1f} [{p['diff_ci_low']:.1f},{p['diff_ci_high']:.1f}] bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g}" for m, p in r["vs_v17"].items()))
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware() | {"device": dev}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    df.to_csv(DATA_DIR / "results" / "thesis_v19_ft_level.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
