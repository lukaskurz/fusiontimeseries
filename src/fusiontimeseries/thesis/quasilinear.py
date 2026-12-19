"""Quasilinear (QL) flux estimate from linear-run data. Kept in one place so it can be swapped.

QL saturation rules (QuaLiKiz, TGLF) write the saturated flux as a sum over binormal modes:

    Q_QL = C * sum_ky  W(ky) * |phi_sat(ky)|^2

with W(ky) the linear flux weight (flux per unit |phi|^2 of the linear eigenmode) and
|phi_sat|^2 a saturation amplitude. The default here is the mixing-length rule
|phi_sat|^2 = gamma(ky) / ky^2, summed over unstable modes only (gamma > 0). The single
constant C is fitted on the training split, in log space, so it is the geometric-mean ratio.
"""

from __future__ import annotations

import numpy as np

from fusiontimeseries.thesis.data import Simulation


def mixing_length_amplitude(ky: np.ndarray, gamma: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """|phi_sat(ky)|^2 = gamma^alpha / ky^2 for unstable modes, 0 otherwise (and at ky = 0)."""
    amp = np.zeros_like(gamma, dtype=float)
    m = (gamma > 0) & (ky > 0)
    amp[m] = gamma[m] ** alpha / ky[m] ** 2
    return amp


def q_ql_raw(sim: Simulation, alpha: float = 1.0) -> float:
    """Unscaled QL estimate: sum_ky W(ky) * |phi_sat(ky)|^2. NaN if the linear data is missing."""
    if sim.lin_ky is None or sim.lin_gamma is None or sim.lin_weight is None:
        return float("nan")
    w = np.nan_to_num(sim.lin_weight, nan=0.0)
    return float(np.sum(w * mixing_length_amplitude(sim.lin_ky, sim.lin_gamma, alpha)))


def fit_scale(raw: np.ndarray, qbar: np.ndarray, min_q: float = 1.0) -> float:
    """Fit C in Q-bar ~ C * raw on turbulent runs (Q-bar > min_q, raw > 0), in log space."""
    m = (qbar > min_q) & (raw > 0) & np.isfinite(raw)
    return float(np.exp(np.mean(np.log(qbar[m]) - np.log(raw[m]))))
