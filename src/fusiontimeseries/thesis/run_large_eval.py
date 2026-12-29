"""Experiment thesis_v31_large_eval: benchmark target on 35/28, on all runs (CV) and on held-out regions.

    uv run --no-sync --with tabicl python -m fusiontimeseries.thesis.run_large_eval cheap {split,cv,cluster}
    uv run --no-sync python -m fusiontimeseries.thesis.run_large_eval tsfm {bolt,ft}
    uv run --no-sync python -m fusiontimeseries.thesis.run_large_eval summarize
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_h1_retrieval import CTX, HORIZON, TAIL, TGT, _device, _lin_vectors, is_sibling, make_example, rank
from fusiontimeseries.thesis.run_honest_pick import CANDIDATES, fit_predict
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.run_regressors import features
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v31_large_eval"
CSV = DATA_DIR / "results"
PW_TEST_IDS = (8, 115, 131, 148, 235, 262)
SCHEMES = ("split", "cv", "cluster")
CANDS = [c for c in CANDIDATES if c != "rule_boost"]


def load():
    sims = [s for s in load_simulations("adiabatic", with_trace_only=False) if s.qbar_pw is not None and s.lin_gamma is not None and s.lin_weight is not None]
    P = np.array([[s.params[k] for k in ("q", "shat", "rlt_i", "rln")] for s in sims])
    groups = np.unique(np.round(P, 4), axis=0, return_inverse=True)[1].ravel()
    return sims, P, groups


def folds(scheme: str, sims, P, groups) -> list[tuple[np.ndarray, np.ndarray]]:
    sp = np.array([s.split for s in sims])
    if scheme == "split":
        return [(np.where(sp == "train")[0], np.where(sp != "train")[0])]
    if scheme == "cv":
        return list(GroupKFold(5).split(P, groups=groups))
    lab = KMeans(5, n_init=20, random_state=0).fit_predict((P - P.mean(0)) / P.std(0))
    return [(np.where(lab != c)[0], np.where(lab == c)[0]) for c in range(5)]


def cheap(scheme: str) -> None:
    from tabicl import TabICLRegressor

    t0 = time.perf_counter()
    sims, P, groups = load()
    F = features(sims, "adiabatic")
    y = np.array([s.qbar_pw for s in sims], float)
    raw = np.array([q_ql_raw(s) for s in sims])
    gam = np.stack([np.nan_to_num(s.lin_gamma, nan=0.0) for s in sims])
    ly, rows = np.log1p(np.clip(y, 0, None)), []
    for f, (tr, te) in enumerate(folds(scheme, sims, P, groups)):
        cv = {c: np.zeros(len(sims)) for c in CANDS}
        for a, b in GroupKFold(5).split(tr, groups=groups[tr]):
            ql = fit_scale(raw[tr[a]], y[tr[a]]) * raw
            for c in CANDS:
                cv[c][tr[b]] = fit_predict(c, F, y, ql, [], sims, tr[a], tr[b])
        pick = min(CANDS, key=lambda c: np.mean((cv[c][tr] - y[tr]) ** 2))
        ql = fit_scale(raw[tr], y[tr]) * raw
        base = np.log1p(np.clip(ql, 0, None))
        X = F["params+lin"]
        tab = np.expm1(np.asarray(TabICLRegressor(device="cpu", random_state=42).fit(X[tr], (ly - base)[tr]).predict(X[te])) + base[te])
        nn = np.argsort(((gam[te][:, None] - gam[tr][None]) ** 2).sum(-1), axis=1)[:, :10]
        d = pd.DataFrame({"name": [sims[i].name for i in te], "split": [sims[i].split for i in te], "fold": f, "pick_name": pick, "y": y[te], "rlt": P[te, 2],
                          "pick": fit_predict(pick, F, y, ql, [], sims, tr, te), "tabicl": tab, "ql": ql[te], "knn_gamma": y[tr][nn].mean(1), "const": y[tr].mean()})
        rows.append(d)
        print(f"{scheme} fold {f}: n={len(te)} pick {pick} ({time.perf_counter() - t0:.0f} s)", flush=True)
    pd.concat(rows).to_csv(CSV / f"thesis_v31_cheap_{scheme}.csv", index=False)


def full_example(s, idx: int):
    """Example with its whole trace (80 + 186 points), as in the Practical Work.

    ``make_example`` of thesis_v2 keeps only 64 points after the context, so its examples stop at t = 173.
    """
    return make_example(s, idx).model_copy(update={"target": s.qi[CTX:HORIZON].astype(np.float32).tolist()})


def tsfm(model: str) -> None:
    from fusiontimeseries.benchmarking.few_shot.few_shot_utils import FewShotConfig
    from fusiontimeseries.benchmarking.few_shot.presentation import make_concat_forecast_fn
    from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import PREDICT_FACTORIES, chronos2_predict_from_pipeline
    from fusiontimeseries.benchmarking.few_shot.selection import select_examples_mmr

    t0, dev = time.perf_counter(), _device()
    sims, P, groups = load()
    feats = {s.name: _lin_vectors(s) for s in sims}
    if model == "bolt":
        base = PREDICT_FACTORIES["chronos_bolt"](device=dev, point_stat="median")
        predict_for, settings, schemes = (lambda p: base), ("level", "shape"), SCHEMES
        extra = ("lin_gamma", "oracle", "level_pwpool", "shape_pwpool")
    else:
        from fusiontimeseries.benchmarking.few_shot.finetuned import load_finetuned_chronos2, raw_param_tensor
        from fusiontimeseries.lib.conditioning import ConditionRegistry
        from fusiontimeseries.thesis.run_finetuned import MODELS

        path, window = MODELS["ft"]
        base = chronos2_predict_from_pipeline(load_finetuned_chronos2(path, dev, context_window=window), "median")

        def predict_for(p):
            op = raw_param_tensor({"shat": p["shat"], "q": p["q"], "rlt": p["rlt_i"], "rln": p["rln"]})

            def predict(context, n):
                with ConditionRegistry.patch(op_params=op):
                    return base(context, n)

            return predict

        settings, schemes, extra = ("k0", "level", "shape"), ("split",), ("lin_gamma", "oracle", "level_pwpool", "shape_pwpool")
    rows = []
    # The Practical Work's own example pool (245 traces, offset [0::3]); none of them is a test_id / test_ood run.
    from fusiontimeseries.benchmarking.few_shot.few_shot_utils import create_example_pool

    pw_pool = create_example_pool(exclude_ids=set(PW_TEST_IDS), target_length=None)
    pw_level = np.array([np.mean(e.context) for e in pw_pool])
    for scheme in schemes:
        for tr, te in folds(scheme, sims, P, groups):
            for i in te:
                q = sims[i]
                pool = [sims[j] for j in tr if not is_sibling(sims[j], q) and sims[j].qbar_pw >= 1 and len(sims[j].qi) >= HORIZON]
                qi = q.qi[:HORIZON].astype(np.float32)
                forecast = make_concat_forecast_fn(predict_for(q.params), "shared")
                for st in settings + (extra if scheme == "split" else ()):
                    if st == "k0":
                        ex = []
                    elif st == "level":
                        ex = [full_example(pool[j], int(j)) for j in rank("ctx_level", q, pool, {}, 0)[:5][::-1]]
                    elif st == "lin_gamma":
                        ex = [full_example(pool[j], int(j)) for j in rank("lin_gamma", q, pool, feats, 0)[:5][::-1]]
                    elif st == "level_pwpool":
                        ex = [pw_pool[j] for j in np.argsort(np.abs(pw_level - qi[:CTX].mean()), kind="stable")[:5][::-1]]
                    elif st == "shape_pwpool":
                        ex = select_examples_mmr(pw_pool, 5, qi[:CTX])
                    elif st == "oracle":
                        ex = [full_example(p, j) for j, p in enumerate(sorted(pool, key=lambda p: abs(p.qbar_pw - q.qbar_pw))[:5][::-1])]
                    else:
                        ex = select_examples_mmr([full_example(p, j) for j, p in enumerate(pool)], 5, qi[:CTX])
                    cfg = FewShotConfig(model_slug=model, model_prediction_length=TGT, relevant_prediction_tail=TAIL, start_context_length=CTX, k_shot=len(ex), normalization="shared")
                    rows.append({"scheme": scheme, "name": q.name, "method": f"{model}_{st}", "pred": float(np.mean(forecast(qi, ex, cfg)[-TAIL:]))})
        print(f"{model} {scheme} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(CSV / f"thesis_v31_tsfm_{model}.csv", index=False)


def summarize() -> None:
    ts = pd.concat(pd.read_csv(CSV / f"thesis_v31_tsfm_{m}.csv") for m in ("bolt", "ft"))
    res: dict = {"hardware": hardware()}
    for scheme in SCHEMES:
        d = pd.read_csv(CSV / f"thesis_v31_cheap_{scheme}.csv").set_index("name")
        t = ts[ts.scheme == scheme].pivot(index="name", columns="method", values="pred")
        d = d.join(t)
        ms = ["pick", "tabicl", "knn_gamma", "ql", "const", *t.columns]
        assert d[ms].notna().all().all()
        if scheme == "split":
            sets = {"test_id": d[d.split == "test_id"], "test_ood": d[d.split == "test_ood"], "both": d}
        elif scheme == "cv":
            q = d.y.quantile([1 / 3, 2 / 3]).to_numpy()
            tb = d[d.y >= 1]
            sets = {"all": d, "stable y<1": d[d.y < 1], "turbulent": tb} | {f"level tercile {i + 1}": g for i, (_, g) in enumerate(tb.groupby(pd.qcut(tb.y, 3)))}
        else:
            sets = {"all": d, "turbulent": d[d.y >= 1]} | {f"region {c} (R/L_T {g.rlt.mean():.1f})": g for c, g in d.groupby("fold")}
        res[scheme] = {"picks": d.groupby("fold").pick_name.first().to_dict()}
        print(f"\n=== {scheme} picks {res[scheme]['picks']}")
        for lab, g in sets.items():
            yy = g.y.to_numpy()
            r = {m: rmse_ci(yy, g[m].to_numpy()) | {"bias": float(np.mean(g[m] - yy)), "mae": float(np.mean(np.abs(g[m] - yy)))} for m in ms}
            print(f"{lab} n={len(g)} mean {yy.mean():.0f}: " + "  ".join(f"{m} {v['rmse']:.1f}[{v['ci_low']:.0f},{v['ci_high']:.0f}]b{v['bias']:+.0f}" for m, v in r.items()))
            if lab in ("test_id", "test_ood", "both", "all", "turbulent"):
                r["pick_vs"] = {m: paired(yy, g["pick"].to_numpy(), g[m].to_numpy()) for m in ms if m not in ("pick", "const")}
                print("    pick minus: " + "  ".join(f"{m} {p['rmse_diff']:+.1f}[{p['diff_ci_low']:.1f},{p['diff_ci_high']:.1f}] wp{p['wilcoxon_p']:.1g}" for m, p in r["pick_vs"].items()))
            res[scheme][lab] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {"cheap": cheap, "tsfm": tsfm}[sys.argv[1]](sys.argv[2]) if sys.argv[1] != "summarize" else summarize()
