"""Experiment thesis_v34_guided_curve: fix the predicted end level, then fill in the flux curve.

    uv run --no-sync python -m fusiontimeseries.thesis.run_guided_curve
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from fusiontimeseries.thesis.data import DATA_DIR, DT
from fusiontimeseries.thesis.finetune_t0 import REPO, WINDOW
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, TAIL, _device, is_sibling
from fusiontimeseries.thesis.run_honest_pick import fit_predict
from fusiontimeseries.thesis.run_large_eval import load
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import features
from fusiontimeseries.thesis.run_trajectory import mean_ci, paired_mean
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = REPO / "results" / "thesis_v34_guided_curve"
CKPT = REPO / "outputs" / "thesis-t0-ft-0" / "lora_weights.pt"
CANDS = ["gp_resid[params+lin]", "gp_resid[params+lin+growth]", "gp_resid[params+growth]"]
STATS = ["rise", "overshoot", "fluct"]
GRID = np.arange(1, HORIZON + 1)


def stats_of(x: np.ndarray) -> dict[str, float]:
    sm = np.convolve(np.pad(x, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    lvl = max(float(x[-TAIL:].mean()), 1e-3)
    hit = sm >= 0.5 * lvl
    return {"rise": (int(np.argmax(hit)) + 1) * DT, "overshoot": float(sm.max()) / lvl, "fluct": float(x[-TAIL:].std()) / lvl}


def crps(m: np.ndarray, y: np.ndarray) -> float:
    """Fair ensemble CRPS, averaged over time (equals the MAE for one curve)."""
    k = len(m)
    spread = np.abs(m[:, None] - m[None]).sum((0, 1)) / (2 * k * (k - 1)) if k > 1 else 0.0
    return float(np.mean(np.abs(m - y).mean(0) - spread))


def main() -> None:
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    sims, P, groups = load()
    F = features(sims, "adiabatic")
    y = np.array([s.qbar_pw for s in sims], float)
    raw = np.array([q_ql_raw(s) for s in sims])
    gam = np.stack([np.clip(np.nan_to_num(s.lin_gamma, nan=0.0), 0, None) for s in sims])
    gmax = np.maximum(gam.max(1), 1e-3)
    growth = np.column_stack([np.log(gmax), np.log(np.maximum(gam.sum(1), 1e-3))])
    F["params+lin+growth"] = np.hstack([F["params+lin"], growth])
    F["params+growth"] = np.hstack([P, growth, F["lin"][:, -1:]])
    tr = np.where([s.split == "train" for s in sims])[0]
    te = np.where([s.split != "train" and s.qbar_pw >= 1 for s in sims])[0]
    ref = pd.read_csv(DATA_DIR / "results" / "thesis_v32_all.csv").set_index("name")
    te = np.array([i for i in te if sims[i].name in ref.index])
    assert len(te) == len(ref) == 59

    # (A) extra growth-rate inputs
    oof, test = {c: np.zeros(len(sims)) for c in CANDS}, {}
    for a, b in GroupKFold(5).split(tr, groups=groups[tr]):
        ql = fit_scale(raw[tr[a]], y[tr[a]]) * raw
        for c in CANDS:
            oof[c][tr[b]] = fit_predict(c, F, y, ql, [], sims, tr[a], tr[b])
    ql = fit_scale(raw[tr], y[tr]) * raw
    res: dict = {"A": {}}
    hi = [i for i in te if y[i] >= np.quantile(y[te], 2 / 3)]
    for c in CANDS:
        test[c] = np.zeros(len(sims))
        test[c][te] = fit_predict(c, F, y, ql, [], sims, tr, te)
        r = {"cv_rmse": float(np.sqrt(np.mean((oof[c][tr] - y[tr]) ** 2)))}
        for lab, ix in (("id", [i for i in te if sims[i].split == "test_id"]), ("ood", [i for i in te if sims[i].split == "test_ood"]), ("all", te), ("high", hi)):
            r[lab] = rmse_ci(y[ix], test[c][ix]) | {"bias": float(np.mean(test[c][ix] - y[ix]))}
        r["vs_current"] = paired(y[te], test[c][te], test[CANDS[0]][te])
        res["A"][c] = r
        d = r["vs_current"]
        print(f"A {c:30s} CV {r['cv_rmse']:.1f} | " + "  ".join(f"{k} {r[k]['rmse']:.1f} (b{r[k]['bias']:+.0f})" for k in ("id", "ood", "all", "high")) + f" | vs current {d['rmse_diff']:+.1f} [{d['diff_ci_low']:.1f},{d['diff_ci_high']:.1f}]")
    print(f"  check: current vs thesis_v32 pick, max difference {np.abs(test[CANDS[0]][te] - ref.pick[[sims[i].name for i in te]].to_numpy()).max():.2f}  ({time.perf_counter() - t0:.0f} s)")

    # (B) curves
    g, p = StandardScaler().fit(F["_gamma"][tr]), StandardScaler().fit(P[tr])
    X = np.hstack([g.transform(F["_gamma"]) * np.sqrt(0.5 / 32), p.transform(P) * np.sqrt(1 / 4)])
    pool = np.array([j for j in tr if len(sims[j].qi) >= HORIZON and y[j] >= 1])

    def curves(i: int, k: int, power: float, level: float | None) -> np.ndarray:
        al = np.array([j for j in pool if j != i and not is_sibling(sims[j], sims[i])])
        out = []
        for j in al[np.argsort(np.linalg.norm(X[al] - X[i], axis=1), kind="stable")[:k]]:
            z = np.asarray(sims[j].qi[:HORIZON], float)
            z = np.interp(GRID * (gmax[i] / gmax[j]) ** power, GRID, z) if power else z
            out.append(z * (level / max(z[-TAIL:].mean(), 1e-3)) if level is not None else z)
        return np.stack(out)

    truth = {i: np.asarray(sims[i].qi[:HORIZON], float) for i in [*pool, *te]}
    tune = {(k, pw): float(np.mean([crps(curves(i, k, pw, max(oof[CANDS[0]][i], 1e-3)), truth[i]) for i in pool])) for k in (3, 5, 10) for pw in (0.0, 0.35, 1.0)}
    k, pw = min(tune, key=tune.get)
    print("B train CRPS", {f"k{a} p{b}": round(v, 2) for (a, b), v in tune.items()}, f"-> k {k}, p {pw} ({time.perf_counter() - t0:.0f} s)")

    from fusiontimeseries.benchmarking.few_shot.finetuned import load_finetuned_chronos2, raw_param_tensor
    from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline
    from fusiontimeseries.lib.conditioning import ConditionRegistry
    from fusiontimeseries.thesis.run_h2_t0 import forecast_t0

    dev = _device()
    ft = chronos2_predict_from_pipeline(load_finetuned_chronos2(CKPT, dev, context_window=WINDOW), "mean")
    const = {s: float(np.median([stats_of(truth[i])[s] for i in pool])) for s in STATS}
    rows, keep = [], {}
    for i in te:
        s, lvl = sims[i], max(float(ref.pick[sims[i].name]), 1e-3)
        sc = curves(i, k, pw, lvl)
        op = raw_param_tensor({"shat": s.params["shat"], "q": s.params["q"], "rlt": s.params["rlt_i"], "rln": s.params["rln"]})

        def ftp(ctx, n, op=op):
            with ConditionRegistry.patch(op_params=op):
                return ft(ctx, n)

        f = np.asarray(forecast_t0(ftp, [c.astype(np.float32) for c in sc[:5][::-1]]), float)[:HORIZON]
        f = np.clip(f, 0, None)
        m = {"unscaled": curves(i, k, 0.0, None), "scaled": sc, "scaled_true": curves(i, k, pw, float(y[i])), "chronos": (f * lvl / max(f[-TAIL:].mean(), 1e-3))[None], "flat": np.full((1, HORIZON), lvl)}
        keep[s.name] = {"truth": truth[i]} | m
        t = stats_of(truth[i])
        for name, c in m.items():
            q = pd.DataFrame([stats_of(z) for z in c]).median()
            rows.append({"name": s.name, "split": s.split, "method": name, "crps": crps(c, truth[i]), "median_rmse": float(np.sqrt(np.mean((np.median(c, 0) - truth[i]) ** 2)))}
                        | {z: float(abs(q[z] - t[z])) for z in STATS} | {f"{z}_pred": float(q[z]) for z in STATS} | {f"{z}_true": t[z] for z in STATS})
        rows.append({"name": s.name, "split": s.split, "method": "const", "crps": np.nan, "median_rmse": np.nan} | {z: abs(const[z] - t[z]) for z in STATS})
    d = pd.DataFrame(rows)
    d.to_csv(DATA_DIR / "results" / "thesis_v34_guided_curve.csv", index=False)
    np.savez_compressed(DATA_DIR / "results" / "thesis_v34_curves.npz", **{f"{n}|{m}": v for n, c in keep.items() for m, v in c.items()})
    res["B"] = {"train_crps": {f"k{a}_p{b}": v for (a, b), v in tune.items()}, "k": k, "power": pw, "const": const}
    for met in ("crps", "median_rmse", *STATS):
        t = d.pivot(index="name", columns="method", values=met).dropna(axis=1)
        res["B"][met] = {m: mean_ci(t[m].to_numpy()) | {"by_split": d[d.method == m].groupby("split")[met].mean().to_dict()} for m in t}
        print(f"B {met:12s}" + "  ".join(f"{m} {v['mean']:.2f} [{v['ci_low']:.2f},{v['ci_high']:.2f}]" for m, v in res["B"][met].items()))
        for a, b in (("scaled", "unscaled"), ("chronos", "scaled"), ("scaled", "const"), ("chronos", "const")):
            if a in t and b in t:
                q = res["B"][met][f"{a}_vs_{b}"] = paired_mean(t[a].to_numpy(), t[b].to_numpy())
                print(f"     {a} - {b}: {q['diff']:+.2f} [{q['ci_low']:.2f},{q['ci_high']:.2f}] w{q['wilcoxon_p']:.2g}")
    corr = {m: {z: float(g[f"{z}_pred"].corr(g[f"{z}_true"], method="spearman")) for z in STATS} for m, g in d[d.method.isin(["unscaled", "scaled", "chronos"])].groupby("method")}
    res["B"]["spearman"] = corr
    print("B Spearman pred vs true", {m: {z: round(v, 2) for z, v in c.items()} for m, c in corr.items()})
    print("B medians true/pred", {z: (round(d[f"{z}_true"].median(), 2), {m: round(d[d.method == m][f"{z}_pred"].median(), 2) for m in ("scaled", "chronos")}) for z in STATS}, "const", {z: round(v, 2) for z, v in const.items()})
    res["hardware"] = hardware() | {"device": dev}
    res["runtime_s"] = round(time.perf_counter() - t0, 1)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    print("runtime", res["runtime_s"])


if __name__ == "__main__":
    main()
