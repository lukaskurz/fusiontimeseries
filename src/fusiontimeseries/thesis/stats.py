"""Shared statistics for thesis experiments: RMSE with bootstrap CI and paired tests.

Same conventions as the Practical Work (``benchmarking/few_shot/harness.paired_comparison``):
10k bootstrap resamples, 95% percentile CIs, Wilcoxon signed-rank on paired squared errors.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

N_BOOT = 10_000


def rmse_ci(y: np.ndarray, pred: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """RMSE and its 95% bootstrap CI over runs."""
    sq = (np.asarray(pred, float) - np.asarray(y, float)) ** 2
    idx = np.random.default_rng(seed).integers(0, len(sq), size=(n_boot, len(sq)))
    boot = np.sqrt(sq[idx].mean(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": int(len(sq)), "rmse": float(np.sqrt(sq.mean())), "ci_low": float(lo), "ci_high": float(hi)}


def paired(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Paired comparison a vs b on the same runs. ``rmse_diff < 0`` means a is better."""
    y = np.asarray(y, float)
    a = (np.asarray(pred_a, float) - y) ** 2
    b = (np.asarray(pred_b, float) - y) ** 2
    d = a - b
    try:
        w = stats.wilcoxon(d) if not np.allclose(d, 0) else None
        w_p = float(w.pvalue) if w is not None else 1.0
    except ValueError:
        w_p = None
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))
    boot = np.sqrt(a[idx].mean(1)) - np.sqrt(b[idx].mean(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1.0, 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0))))
    return {
        "n": int(len(y)),
        "rmse_a": float(np.sqrt(a.mean())),
        "rmse_b": float(np.sqrt(b.mean())),
        "rmse_diff": float(np.sqrt(a.mean()) - np.sqrt(b.mean())),
        "diff_ci_low": float(lo),
        "diff_ci_high": float(hi),
        "bootstrap_p": p,
        "wilcoxon_p": w_p,
    }
