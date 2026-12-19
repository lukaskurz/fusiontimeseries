"""Experiment thesis_v1_ql_baseline (H3): C * Q_QL vs a constant prediction of Q-bar.

    uv run --no-sync python -m fusiontimeseries.thesis.run_ql_baseline

Writes aggregate metrics to ``results/thesis_v1_ql_baseline/metrics.json`` (committed) and
per-run predictions to ``data/ukaea/results/thesis_v1_ql_baseline.csv`` (restricted, not committed).
"""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v1_ql_baseline"
OLD_ID = ["iteration_8", "iteration_115", "iteration_131", "iteration_148", "iteration_235", "iteration_262"]
OLD_OOD = [f"ood_iteration_{i}" for i in range(5)]


def hardware() -> dict:
    """Machine description for the write-up."""
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        cpu = platform.processor()
    return {"cpu": cpu, "n_cpu": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version()}


def evaluate(kind: str) -> tuple[dict, pd.DataFrame]:
    sims = load_simulations(kind, with_trace_only=False)
    df = pd.DataFrame(
        {
            "name": [s.name for s in sims],
            "split": [s.split for s in sims],
            "qbar": [s.qbar for s in sims],
            "qbar_pw": [s.qbar_pw for s in sims],
            "ql_raw": [q_ql_raw(s) for s in sims],
        }
    )
    train = df[df.split == "train"]
    c = fit_scale(train.ql_raw.to_numpy(), train.qbar.to_numpy())
    df["pred_ql"] = c * df.ql_raw
    df["pred_const"] = train.qbar.mean()
    res: dict = {"C": c, "train_mean": float(train.qbar.mean()), "splits": {}}
    for split in ["test_id", "test_ood"]:
        s = df[df.split == split]
        y = s.qbar.to_numpy()
        res["splits"][split] = {
            "ql": rmse_ci(y, s.pred_ql.to_numpy()),
            "const": rmse_ci(y, s.pred_const.to_numpy()),
            "ql_vs_const": paired(y, s.pred_ql.to_numpy(), s.pred_const.to_numpy()),
            "spearman": float(s[["ql_raw", "qbar"]].corr("spearman").iloc[0, 1]),
        }
    if kind == "adiabatic":
        res["old_pw_testset"] = {}
        for lab, names in [("old_id_6", OLD_ID), ("old_ood_5", OLD_OOD)]:
            s = df.set_index("name").loc[names]
            res["old_pw_testset"][lab] = {
                tgt: {
                    "ql": rmse_ci(s[tgt].to_numpy(), s.pred_ql.to_numpy()),
                    "const": rmse_ci(s[tgt].to_numpy(), s.pred_const.to_numpy()),
                }
                for tgt in ["qbar", "qbar_pw"]
            }
    df["kind"] = kind
    return res, df


def main() -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    out = {"experiment": "thesis_v1_ql_baseline", "target": "Qi_fluxavg", "hardware": hardware()}
    frames = []
    for kind in ["adiabatic", "kinetic"]:
        out[kind], df = evaluate(kind)
        frames.append(df)
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    out["runtime"] = {
        "wall_s": round(wall, 2),
        "cpu_s": round(cpu, 2),
        "mean_cpu_load_cores": round(cpu / wall, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),  # macOS: bytes
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2))
    (DATA_DIR / "results").mkdir(exist_ok=True)
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v1_ql_baseline.csv", index=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
