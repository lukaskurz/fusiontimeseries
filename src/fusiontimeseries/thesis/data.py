"""Loader for the UKAEA gyrokinetics data used in the thesis.

One :class:`Simulation` per run, built from the files that ``data/download_ukaea.py``
puts into ``data/ukaea/``:

* ``summary/{adiabatic,kinetic}.parquet``: inputs, split, Q-bar, linear spectra, QL weights.
* ``adiabatic_runs/av0_*.npz``: the 300 GKW runs (frame fluxes; long trace where kept).
* ``adiabatic_extra/av0x_*.npz``: the 25 extra test_id runs.
* ``adiabatic_ood/*.pkl``: the 28 test_ood runs.
* ``kinetic/*.npz``: the kinetic runs (two species).

Every flux trace is put on one uniform grid, ``t = DT, 2 DT, ...`` with ``DT = 1.2``
(R/v_th). That is GKW's frame spacing and equals our Practical Work ``[2::3]`` subsampling
of the 800-step ``fluxes.dat`` (dt 0.4), so ``trace[:266]`` is exactly the old benchmark trace.
Kinetic runs are stored on their own (sometimes thinned) time axes and are interpolated.

Two targets are kept side by side:

* ``qbar``: the dataset's Q-bar, ``Qi_fluxavg`` (mean ion heat flux from the saturation
  time to the end of the run, t up to ~1000). Same definition as the GyroSwin dataloader.
* ``qbar_pw``: the Practical Work target, the mean of the last 80 grid points with t <= 320.

Restricted data: never commit anything under ``data/ukaea``.
"""

from __future__ import annotations

import glob
import json
import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "ukaea"
DT = 1.2
PW_T_END = 320.0
PW_TAIL = 80
SUFFIX = "_ifft_realpotens"

PARAM_COLS = ["q", "shat", "rlt_i", "rln", "rlt_e", "te_ti", "eps", "beta", "collisionality"]
"""Input columns kept per run. The Practical Work used the first four."""


@dataclass
class Simulation:
    """One gyrokinetic run with its trace, target and linear features."""

    name: str
    kind: str  # "adiabatic" or "kinetic"
    split: str  # "train", "test_id" or "test_ood" (the dataset's own split)
    test_set: str | None
    params: dict[str, float]
    t: np.ndarray  # uniform grid, DT spacing, starting at DT
    qi: np.ndarray  # ion heat flux on t
    qe: np.ndarray | None  # electron heat flux on t (kinetic only)
    qbar: float  # dataset Q-bar (Qi_fluxavg)
    qbar_pw: float | None  # Practical Work target, None if the trace ends before t = 320
    saturation_time: float | None
    lin_ky: np.ndarray
    lin_gamma: np.ndarray
    lin_omega: np.ndarray | None
    lin_weight: np.ndarray  # quasilinear ion heat-flux weight per ky (NaN at ky = 0)
    source: str  # which file and array the trace came from
    extra: dict = field(default_factory=dict)

    @property
    def t_end(self) -> float:
        return float(self.t[-1]) if len(self.t) else 0.0


def to_grid(t: np.ndarray, y: np.ndarray, t_end: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a trace onto the uniform grid DT, 2 DT, ... up to its last time."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(t)
    t, y = t[order], y[order]
    end = t[-1] if t_end is None else min(t_end, t[-1])
    n = int(np.floor(end / DT + 1e-6))
    grid = DT * np.arange(1, n + 1)
    grid = grid[grid >= t[0] - 1e-6] if t[0] > DT + 1e-6 else grid
    return grid, np.interp(grid, t, y)


def pw_target(t: np.ndarray, qi: np.ndarray) -> float | None:
    """Practical Work target: mean of the last 80 grid points with t <= 320."""
    m = t <= PW_T_END + 1e-6
    if m.sum() < 266:  # trace does not reach t = 319.2
        return None
    return float(qi[m][-PW_TAIL:].mean())


@lru_cache(maxsize=2)
def summary(kind: str) -> pd.DataFrame:
    """The dataset's summary table, indexed by run name."""
    return pd.read_parquet(DATA_DIR / "summary" / f"{kind}.parquet").set_index("name")


def _best_trace(d, kinetic: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str] | None:
    """Pick the longest available flux record: full trace or stored frames."""
    cands = []
    if "trace.flux" in d and np.ndim(d["trace.flux"]) == 2 and len(d["trace.flux"]) > 1:
        f = np.asarray(d["trace.flux"])
        qi, qe = (f[:, 1], f[:, 4]) if kinetic else (f[:, 1], None)
        cands.append((np.asarray(d["trace.t"]), qi, qe, "trace"))
    if "frames.flux" in d and len(d["frames.flux"]) > 1:
        f = np.asarray(d["frames.flux"])
        qe = f[:, 1, 1] if kinetic else None
        cands.append((np.asarray(d["frames.t"]), f[:, 0, 1], qe, "frames"))
    if not cands:
        return None
    return max(cands, key=lambda c: c[0][-1])


def _records() -> list[tuple[str, str, dict]]:
    """(kind, run name, arrays) for every downloaded run."""
    out = []
    for p in sorted(glob.glob(str(DATA_DIR / "adiabatic_runs" / "*.npz"))) + sorted(
        glob.glob(str(DATA_DIR / "adiabatic_extra" / "*.npz"))
    ):
        d = dict(np.load(p))
        name = str(d.get("old_folder_name", "")).removesuffix(SUFFIX)
        if not name:  # adiabatic_extra files carry the name in the manifest
            man = json.loads(Path(p.removesuffix(".npz") + ".manifest.json").read_text())
            name = man["provenance"]["old_folder_name"].removesuffix(SUFFIX)
        out.append(("adiabatic", name, d | {"_file": p}))
    for p in sorted(glob.glob(str(DATA_DIR / "adiabatic_ood" / "*.pkl"))):
        m = pickle.load(open(p, "rb"))
        d = {"frames.t": m["frames"]["timesteps"], "frames.flux": m["fluxes"]["flux"]}
        if m["trace"]["flux"] is not None:
            # The pkl trace has no time axis; it is sampled every DT from t = DT on.
            d["trace.flux"] = m["trace"]["flux"]
            d["trace.t"] = DT * np.arange(1, len(m["trace"]["flux"]) + 1)
        out.append(("adiabatic", Path(p).stem.removesuffix(SUFFIX), d | {"_file": p}))
    for p in sorted(glob.glob(str(DATA_DIR / "kinetic" / "*.npz"))):
        d = dict(np.load(p))
        out.append(("kinetic", str(d["old_folder_name"]).removesuffix(SUFFIX), d | {"_file": p}))
    return out


def _arr(x) -> np.ndarray | None:
    return None if x is None or (np.isscalar(x) and pd.isna(x)) else np.asarray(x, dtype=float)


def load_simulations(kind: str | None = None, with_trace_only: bool = True) -> list[Simulation]:
    """Load every run that is both in the summary table and downloaded.

    Args:
        kind: "adiabatic", "kinetic" or None for both.
        with_trace_only: drop runs with no usable flux trace (e.g. single-frame stable runs).
    """
    sims = []
    for k, name, d in _records():
        if kind and k != kind:
            continue
        table = summary(k)
        if name not in table.index:
            continue
        row = table.loc[name]
        best = _best_trace(d, kinetic=(k == "kinetic"))
        if best is None:
            if with_trace_only:
                continue
            t = qi = np.array([])
            qe, src = None, "none"
        else:
            t0, qi0, qe0, src = best
            t, qi = to_grid(t0, qi0)
            qe = to_grid(t0, qe0)[1] if qe0 is not None else None
        sims.append(
            Simulation(
                name=name,
                kind=k,
                split=row["split"],
                test_set=row["test_set"],
                params={c: float(row[c]) for c in PARAM_COLS if c in row and pd.notna(row[c])},
                t=t,
                qi=qi,
                qe=qe,
                qbar=float(row["Qi_fluxavg"]),
                qbar_pw=pw_target(t, qi) if len(t) else None,
                saturation_time=None if pd.isna(row["saturation_time"]) else float(row["saturation_time"]),
                lin_ky=_arr(row["lin_ky"]),
                lin_gamma=_arr(row["lin_gamma"]),
                lin_omega=_arr(row["lin_omega"]),
                lin_weight=_arr(row["lin_weight_Qi"]),
                source=f"{Path(d['_file']).name}:{src}",
            )
        )
    return sims


if __name__ == "__main__":
    sims = load_simulations()
    df = pd.DataFrame(
        [(s.kind, s.split, s.t_end, s.qbar_pw is not None) for s in sims], columns=["kind", "split", "t_end", "pw"]
    )
    print(df.groupby(["kind", "split"]).agg(n=("t_end", "size"), t_end_med=("t_end", "median"), pw=("pw", "sum")))
