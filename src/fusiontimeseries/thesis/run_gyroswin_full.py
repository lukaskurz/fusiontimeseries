"""thesis_v32: score the GyroSwin rollouts next to all thesis_v31 methods on the turbulent test runs.

    python -m fusiontimeseries.thesis.run_gyroswin_full <folder with pred_{large,medium}_*.csv>
"""

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.thesis.run_ql_baseline import OLD_ID, OLD_OOD
from fusiontimeseries.thesis.stats import paired, rmse_ci

RES = Path("data/ukaea/results")
OUT = Path("results/thesis_v32_gyroswin_full")


def sim_name(n: str) -> str:
    m = re.fullmatch(r"av0(x?)_(\d+)", n)
    return f"{'extra_' if m[1] else ''}iteration_{int(m[2])}" if m else n


def main() -> None:
    rows = [ln.split(",")[:3] for f in glob.glob(f"{sys.argv[1]}/pred_*.csv") for ln in open(f)]
    g = pd.DataFrame(rows, columns=["size", "name", "pred"]).assign(pred=lambda d: d.pred.astype(float), name=lambda d: d.name.map(sim_name))
    assert not g.duplicated(["size", "name"]).any()
    g = g.pivot(index="name", columns="size", values="pred").add_prefix("gyroswin_")
    d = pd.read_csv(RES / "thesis_v31_cheap_split.csv").set_index("name")
    for m in ("bolt", "ft"):
        t = pd.read_csv(RES / f"thesis_v31_tsfm_{m}.csv").query("scheme == 'split'")
        d = d.join(t.pivot(index="name", columns="method", values="pred"))
    d = d[d.y >= 1].join(g)
    assert d[g.columns].notna().all().all(), d.index[d[g.columns].isna().any(axis=1)].tolist()
    d.to_csv(RES / "thesis_v32_all.csv")
    old = d.index.isin(OLD_ID + OLD_OOD)
    groups = {"id": d.split == "test_id", "ood": d.split == "test_ood", "all": d.y > 0, "benchmark": old, "new": ~old}
    methods = [c for c in d.columns if c not in ("split", "fold", "pick_name", "y", "rlt")]
    out = {}
    for k, mask in groups.items():
        s = d[mask]
        y = s.y.to_numpy()
        out[k] = {}
        for m in methods:
            p = s[m].to_numpy()
            out[k][m] = rmse_ci(y, p) | {"bias": float((p - y).mean()), "pick_vs": paired(y, s.pick.to_numpy(), p), "large_vs": paired(y, s.gyroswin_large.to_numpy(), p)}
        print(f"\n{k} n={len(s)}")
        for m in sorted(methods, key=lambda m: out[k][m]["rmse"]):
            r, q, w = out[k][m], out[k][m]["pick_vs"], out[k][m]["large_vs"]
            print(f"  {m:20s} {r['rmse']:5.1f} [{r['ci_low']:.0f},{r['ci_high']:.0f}] bias {r['bias']:+6.1f} | pick {q['rmse_diff']:+5.1f} [{q['diff_ci_low']:.1f},{q['diff_ci_high']:.1f}] w{q['wilcoxon_p']:.2g} | large {w['rmse_diff']:+5.1f} [{w['diff_ci_low']:.1f},{w['diff_ci_high']:.1f}] w{w['wilcoxon_p']:.2g}")
    s = d
    for a, b in (("pick", "gyroswin_large"), ("tabicl", "gyroswin_large"), ("pick", "ft_k0")):
        r = rmse_ci(s.y.to_numpy(), ((s[a] + s[b]) / 2).to_numpy())
        print(f"mean of {a} + {b}: {r['rmse']:.1f} [{r['ci_low']:.0f},{r['ci_high']:.0f}]", "error correlation", round(float(np.corrcoef(s[a] - s.y, s[b] - s.y)[0, 1]), 2))
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
