"""Experiment thesis_v25_ql_rules: quasilinear rules with 1 to 3 constants.

    uv run --no-sync python -m fusiontimeseries.thesis.run_ql_rules
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v25_ql_rules"
PICK = {"adiabatic": "gp_resid[params]", "kinetic": "rule_boost"}


def spectra(s):
    ky = np.asarray(s.lin_ky, float)
    g = np.nan_to_num(np.asarray(s.lin_gamma, float))
    w = np.clip(np.nan_to_num(np.asarray(s.lin_weight, float)), 0, None)
    m = ky > 0
    return ky[m], g[m], w[m]


def rule(name: str, th: np.ndarray, s) -> float:
    ky, g, w = spectra(s)
    gp = np.clip(g, 0, None)
    C = np.exp(th[0])
    if name == "scaling":
        return C * s.params["q"] * s.params.get("eps", 0.19) ** 2 * s.params["rlt_i"]
    if gp.max() <= 0:
        return 0.0
    i = int(np.argmax(gp / ky))
    gmax, kmax = gp.max(), ky[i]
    if name == "ml_sum":
        return C * np.sum(w * gp / ky**2)
    if name == "ml_pow":
        return C * np.sum(w * gp / ky**2) ** th[1]
    if name == "ml_alpha":
        return C * np.sum(w * gp ** th[1] / ky**2)
    if name == "ml_max":
        return C * np.max(w * gp / ky**2)
    if name == "sat3":
        x = ky / kmax
        b = np.exp(th[2])
        return C * (gp[i] / kmax**2) ** th[1] * np.sum(w * x**b * np.exp(b * (1 - x)))
    if name == "zf_cap":
        vzf = np.max(gp / ky)
        ge = np.where(ky > kmax, np.clip(gp - th[1] * ky * vzf, 0, None), gp)
        return C * np.sum(w * ge / ky**2)
    if name == "threshold":
        return C * max(gmax - th[1], 0.0) ** th[2]
    raise ValueError(name)


INIT = {"ml_sum": [0.0], "ml_pow": [0.0, 1.0], "ml_alpha": [0.0, 1.0], "ml_max": [0.0], "sat3": [0.0, 1.0, 0.0],
        "zf_cap": [0.0, 0.5], "threshold": [0.0, 0.0, 1.0], "scaling": [0.0]}
BOUNDS = {"ml_pow": ([-30, 0.1], [30, 3]), "ml_alpha": ([-30, 0.1], [30, 3]), "sat3": ([-30, -3, -3], [30, 5, 3]),
          "zf_cap": ([-30, 0.0], [30, 2.0]), "threshold": ([-30, -1.0, 0.1], [30, 1.0, 5.0])}


def fit(name, sims, y, idx):
    idx = [i for i in idx if y[i] > 1]

    def res(th):
        p = np.array([rule(name, th, sims[i]) for i in idx])
        return np.log(np.clip(p, 1e-6, None)) - np.log(y[idx])

    th0 = np.array(INIT[name], float)
    if len(th0) == 1:
        th0[0] = -np.median(res(th0))  # closed form for the scale
        return th0
    lo, hi = BOUNDS[name]
    best = None
    for start in (th0, th0 + 0.3, th0 - 0.3):
        st = np.clip(start, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        st[0] = st[0] - np.median(res(st))
        st = np.clip(st, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        r = least_squares(res, st, bounds=(lo, hi), loss="soft_l1")
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def main() -> None:
    t0 = time.perf_counter()
    res, frames = {}, []
    v17 = pd.read_csv(DATA_DIR / "results" / "thesis_v17_honest_pick.csv")
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        y = np.array([s.qbar for s in sims])
        sp = np.array([s.split for s in sims])
        tri, tei = np.where(sp == "train")[0], np.where(sp != "train")[0]
        keys = np.array([hash(tuple(round(s.params[p], 4) for p in ("q", "shat", "rlt_i", "rln"))) for s in sims])
        cv = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in INIT:
                oof = np.zeros(len(sims))
                for a, b in GroupKFold(5).split(tri, groups=keys[tri]):
                    th = fit(name, sims, y, tri[a])
                    oof[tri[b]] = [rule(name, th, sims[i]) for i in tri[b]]
                cv[name] = float(np.sqrt(np.mean((oof[tri] - y[tri]) ** 2)))
            thetas = {n: fit(n, sims, y, tri) for n in INIT}
        pred = {n: np.array([rule(n, thetas[n], sims[i]) for i in tei]) for n in INIT}
        pick = min(cv, key=cv.get)
        df = pd.DataFrame({"kind": kind, "name": [sims[i].name for i in tei], "split": sp[tei], "qbar": y[tei]} | pred)
        vk = v17[v17.kind == kind].set_index("name")[PICK[kind]]
        df["v17_pick"] = df.name.map(vk)
        res[kind] = {"cv_rmse": cv, "cv_pick": pick, "theta": {n: [float(v) for v in t] for n, t in thetas.items()}}
        print(f"== {kind}: CV " + "  ".join(f"{n} {v:.1f}" for n, v in sorted(cv.items(), key=lambda x: x[1])) + f" -> pick {pick}")
        print("   theta " + "  ".join(f"{n} {np.round(t, 3).tolist()}" for n, t in thetas.items()))
        for split, g in df.groupby("split"):
            yy = g.qbar.to_numpy()
            r = {n: rmse_ci(yy, g[n].to_numpy()) for n in list(INIT) + ["v17_pick"]}
            r["vs_ml_sum"] = {n: paired(yy, g[n].to_numpy(), g.ml_sum.to_numpy()) for n in INIT if n != "ml_sum"}
            r["pick_vs_v17"] = paired(yy, g[pick].to_numpy(), g.v17_pick.to_numpy())
            res[kind][split] = r
            print(f"   {split}: " + "  ".join(f"{n} {r[n]['rmse']:.1f}" for n in list(INIT) + ["v17_pick"]))
            print("     vs ml_sum: " + "  ".join(f"{n} {p['rmse_diff']:+.1f} (bp {p['bootstrap_p']:.3f}, wp {p['wilcoxon_p']:.2g})" for n, p in r["vs_ml_sum"].items()))
            p = r["pick_vs_v17"]
            print(f"     CV pick {pick} vs v17: d={p['rmse_diff']:+.1f} bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g}")
        frames.append(df)
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v25_ql_rules.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
