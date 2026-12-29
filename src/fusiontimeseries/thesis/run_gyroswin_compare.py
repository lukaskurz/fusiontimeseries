"""Experiment thesis_v30_gyroswin_compare: t = 0 models on the GyroSwin benchmark (runs and target).

    uv run --no-sync --with tabicl python -m fusiontimeseries.thesis.run_gyroswin_compare

Needs data/ukaea/results/gyroswin_repro.csv (name, large, medium, small, gt; restricted, not in git).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from fusiontimeseries.thesis.data import DATA_DIR, load_simulations
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_h1_retrieval import is_sibling
from fusiontimeseries.thesis.run_honest_pick import CANDIDATES, fit_predict
from fusiontimeseries.thesis.run_ql_baseline import OLD_ID, OLD_OOD, hardware
from fusiontimeseries.thesis.run_regressors import features
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v30_gyroswin_compare"
CANDS = [c for c in CANDIDATES if c != "rule_boost"]


def main() -> None:
    from tabicl import TabICLRegressor

    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    sims = [s for s in load_simulations("adiabatic", with_trace_only=False)
            if s.lin_ky is not None and s.lin_gamma is not None and s.lin_weight is not None and s.qbar_pw is not None]
    names = np.array([s.name for s in sims])
    old = [s for s in sims if s.name in OLD_ID + OLD_OOD]
    F = features(sims, "adiabatic")
    split = np.array([s.split for s in sims])
    keep = np.array([s.split == "train" and not any(is_sibling(s, o) for o in old) for s in sims])
    tr, te = np.where(keep)[0], np.where(split != "train")[0]
    raw = np.array([q_ql_raw(s) for s in sims])
    groups = np.array([hash(tuple(np.round(F["params"][i], 4))) for i in tr])
    gyro = pd.read_csv(DATA_DIR / "results" / "gyroswin_repro.csv").set_index("name")
    res: dict = {"n_train": int(len(tr)), "siblings_removed": int((split == "train").sum() - len(tr))}
    print("train", len(tr), "siblings removed", res["siblings_removed"], "old runs", len(old))
    df = pd.DataFrame({"name": names[te], "split": split[te]})
    for tgt in ("qbar_pw", "qbar"):
        y = np.array([getattr(s, tgt) for s in sims], float)
        cv = {c: np.zeros(len(sims)) for c in CANDS}
        for a, b in GroupKFold(5).split(tr, groups=groups):
            ql = fit_scale(raw[tr[a]], y[tr[a]]) * raw
            for c in CANDS:
                cv[c][tr[b]] = fit_predict(c, F, y, ql, [], sims, tr[a], tr[b])
        cv_rmse = {c: float(np.sqrt(np.mean((cv[c][tr] - y[tr]) ** 2))) for c in CANDS}
        pick = min(cv_rmse, key=cv_rmse.get)
        ql = fit_scale(raw[tr], y[tr]) * raw
        ly, base = np.log1p(np.clip(y, 0, None)), np.log1p(np.clip(ql, 0, None))
        X = F["params+lin"]
        tab = TabICLRegressor(device="cpu", random_state=42).fit(X[tr], (ly - base)[tr]).predict(X[te])
        pred = {"pick": fit_predict(pick, F, y, ql, [], sims, tr, te), "gp[params]": fit_predict("gp[params]", F, y, ql, [], sims, tr, te),
                "tabicl_resid": np.expm1(np.asarray(tab) + base[te]), "ql": ql[te], "const": np.full(len(te), y[tr].mean())}
        d = df.assign(y=y[te], **pred)
        res[tgt] = {"cv_rmse": cv_rmse, "pick": pick}
        print(f"\n== target {tgt}: pick {pick} | CV " + "  ".join(f"{c} {v:.1f}" for c, v in sorted(cv_rmse.items(), key=lambda x: x[1])[:4]))
        for lab, g in [("old_id_6", d[d.name.isin(OLD_ID)]), ("old_ood_5", d[d.name.isin(OLD_OOD)]),
                       ("test_id", d[d.split == "test_id"]), ("test_ood", d[d.split == "test_ood"])]:
            yy = g.y.to_numpy()
            r = {m: rmse_ci(yy, g[m].to_numpy()) for m in pred}
            if lab.startswith("old"):
                gg = gyro.loc[g.name]
                if tgt == "qbar_pw":
                    assert np.allclose(gg["gt"], yy, atol=0.05), "GyroSwin ground truth differs from ours"
                for m in ("large", "medium", "small"):
                    r[f"gyroswin_{m}"] = rmse_ci(yy, gg[m].to_numpy())
                r["vs_gyroswin_large"] = {m: paired(yy, g[m].to_numpy(), gg["large"].to_numpy()) for m in ("pick", "tabicl_resid", "ql")}
            res[tgt][lab] = r
            print(f"{lab:9s} n={len(yy)} " + "  ".join(f"{m} {v['rmse']:.1f} [{v['ci_low']:.0f},{v['ci_high']:.0f}]" for m, v in r.items() if "rmse" in v))
            for m, p in r.get("vs_gyroswin_large", {}).items():
                print(f"      {m} - gyroswin_large {p['rmse_diff']:+.1f} [{p['diff_ci_low']:.1f},{p['diff_ci_high']:.1f}] bp {p['bootstrap_p']:.3f} wp {p['wilcoxon_p']:.2f}")
        df = df.assign(**{f"{tgt}_{k}": v for k, v in ({"y": y[te]} | pred).items()})
    res["runtime"] = {"wall_s": round(time.perf_counter() - t0, 1)}
    res["hardware"] = hardware() | {"device": "cpu"}
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    df.to_csv(DATA_DIR / "results" / "thesis_v30_gyroswin_compare.csv", index=False)
    print(res["runtime"])


if __name__ == "__main__":
    main()
