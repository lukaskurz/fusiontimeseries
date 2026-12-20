"""Experiment thesis_v29_multifidelity: AR1 / NARGP GPs with Q_QL as low fidelity, with and without per-run noise.

    uv run --no-sync python -m fusiontimeseries.thesis.run_multifidelity
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import SEED, features
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v29_multifidelity"
PICK = {"adiabatic": "gp_resid[params]", "kinetic": "rule_boost"}
Z = norm.ppf(0.9)


def time_avg_se(s) -> float:
    if s.saturation_time is None or s.t is None or len(s.qi) < 20:
        return np.nan
    x = np.asarray(s.qi)[np.asarray(s.t) >= s.saturation_time]
    if len(x) < 20:
        return np.nan
    b = np.array([c.mean() for c in np.array_split(x, 10)])
    return float(b.std(ddof=1) / np.sqrt(len(b)))


def gp(alpha):
    k = ConstantKernel() * RBF(length_scale=3.0, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel()
    return GaussianProcessRegressor(k, alpha=alpha, normalize_y=True, n_restarts_optimizer=3, random_state=SEED)


def main() -> None:
    t0 = time.perf_counter()
    res, frames = {}, []
    v17 = pd.read_csv(DATA_DIR / "results" / "thesis_v17_honest_pick.csv")
    v28 = pd.read_csv(DATA_DIR / "results" / "thesis_v28_tabicl.csv")
    for kind in ("adiabatic", "kinetic"):
        sims = [s for s in load_simulations(kind, with_trace_only=False) if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None]
        F = features(sims, kind)
        y = np.array([s.qbar for s in sims])
        sp = np.array([s.split for s in sims])
        tr, te = sp == "train", sp != "train"
        raw = np.array([q_ql_raw(s) for s in sims])
        base = np.log1p(np.clip(fit_scale(raw[tr], y[tr]) * raw, 0, None))
        ly = np.log1p(np.clip(y, 0, None))
        se = np.array([time_avg_se(s) for s in sims])
        alpha_all = (se / (y + 1)) ** 2
        med = np.nanmedian(alpha_all[tr])
        alpha_all = np.where(np.isfinite(alpha_all), alpha_all, med)
        a_, rho = np.polyfit(base[tr], ly[tr], 1)[::-1]
        out, lo, hi = {}, {}, {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for fs in ("params", "params+lin"):
                for kind_mf in ("ar1", "nargp"):
                    for noise in (False, True):
                        name = f"{kind_mf}{'_noise' if noise else ''}[{fs}]"
                        X = F[fs] if kind_mf == "ar1" else np.hstack([F[fs], base[:, None]])
                        sc = StandardScaler().fit(X[tr])
                        tgt = ly - (a_ + rho * base) if kind_mf == "ar1" else ly
                        m = gp(alpha_all[tr] if noise else 1e-10).fit(sc.transform(X[tr]), tgt[tr])
                        mu, sd = m.predict(sc.transform(X[te]), return_std=True)
                        off = (a_ + rho * base[te]) if kind_mf == "ar1" else 0.0
                        out[name] = np.expm1(mu + off)
                        lo[name], hi[name] = np.expm1(mu + off - Z * sd), np.expm1(mu + off + Z * sd)
        df = pd.DataFrame({"kind": kind, "name": [s.name for s, k in zip(sims, te) if k], "split": sp[te], "qbar": y[te]} | out)
        df["v17_pick"] = df.name.map(v17[v17.kind == kind].set_index("name")[PICK[kind]])
        df["tabicl_resid"] = df.name.map(v28[v28.kind == kind].set_index("name")["tabicl_resid[params+lin]"])
        for n in out:
            df[n + "_lo"], df[n + "_hi"] = lo[n], hi[n]
        res[kind] = {"ar1": {"a": float(a_), "rho": float(rho)}, "noise_alpha": {"median": float(med), "n_with_se": int(np.isfinite(se[tr]).sum())}}
        print(f"== {kind}: AR1 a={a_:.3f} rho={rho:.3f}; per-run noise for {np.isfinite(se[tr]).sum()} of {tr.sum()} train runs, median sd(log) {np.sqrt(med):.3f}")
        for split, g in df.groupby("split"):
            yy = g.qbar.to_numpy()
            ms = list(out) + ["tabicl_resid", "v17_pick"]
            r = {m: rmse_ci(yy, g[m].to_numpy()) for m in ms}
            r["vs_v17"] = {m: paired(yy, g[m].to_numpy(), g.v17_pick.to_numpy()) for m in out}
            r["interval80"] = {m: {"coverage": float(np.mean((yy >= g[m + "_lo"]) & (yy <= g[m + "_hi"]))), "width": float(np.mean(g[m + "_hi"] - g[m + "_lo"]))} for m in out}
            res[kind][split] = r
            print(f"   {split}: " + "  ".join(f"{m} {r[m]['rmse']:.1f}" for m in ms))
            print("     vs v17: " + "  ".join(f"{m} {p['rmse_diff']:+.1f} (bp {p['bootstrap_p']:.3f}, wp {p['wilcoxon_p']:.2g})" for m, p in r["vs_v17"].items()))
            print("     80%: " + "  ".join(f"{m} {v['coverage']:.2f}/{v['width']:.0f}" for m, v in r["interval80"].items()))
        frames.append(df)
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.concat(frames).to_csv(DATA_DIR / "results" / "thesis_v29_multifidelity.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
