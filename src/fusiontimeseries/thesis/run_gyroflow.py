"""thesis_v33: score GyroFlow next to all thesis_v32 methods on the 59 turbulent test runs.

    python -m fusiontimeseries.thesis.run_gyroflow <samples.csv> [second samples.csv for a cross-check]

The csv holds the 128 sampled heat fluxes per run (name, gt_authors, samples), written by the public GyroFlow code
(ml-jku/neural-gyrokinetics, generate_samples.py).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.thesis.run_ql_baseline import OLD_ID, OLD_OOD
from fusiontimeseries.thesis.stats import paired, rmse_ci

RES = Path("data/ukaea/results")
OUT = Path("results/thesis_v33_gyroflow")
SHOW = ["gyroflow", "pick", "gyroswin_large", "tabicl", "ft_k0", "ql", "knn_gamma", "const"]


def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path).set_index("name")
    p = d.pop("samples").map(lambda t: np.array(t.split(), float))
    return d.assign(gyroflow=p.map(np.mean), mc_se=p.map(lambda x: x.std(ddof=1) / len(x) ** 0.5), n=p.map(len))


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main() -> None:
    g = load(sys.argv[1])
    d = pd.read_csv(RES / "thesis_v32_all.csv").set_index("name")
    assert set(g.index) == set(d.index) and (g.n == 128).all(), set(g.index) ^ set(d.index)
    d = d.join(g)
    d.to_csv(RES / "thesis_v33_all.csv")
    i, o5 = d.split == "test_id", d.index.isin(OLD_OOD)
    print(f"setup check, authors' reference: ID 31 {rmse(d.gyroflow[i], d.gt_authors[i]):.1f} (README 19.0), old OOD 5 {rmse(d.gyroflow[o5], d.gt_authors[o5]):.1f} (README ~14)")
    print(f"sampling error of the mean: median {d.mc_se.median():.1f}, max {d.mc_se.max():.1f}; qbar_pw vs authors' reference RMS {rmse(d.y, d.gt_authors):.1f}")
    if len(sys.argv) > 2:
        m = load(sys.argv[2]).join(d[["gyroflow", "mc_se"]], rsuffix="_ref")
        z = (m.gyroflow - m.gyroflow_ref) / np.hypot(m.mc_se, m.mc_se_ref)
        print(f"cross-check on {len(m)} runs: RMS difference {rmse(m.gyroflow, m.gyroflow_ref):.1f}, z mean {z.mean():.2f} sd {z.std():.2f}")
    old_id = d.index.isin(OLD_ID)
    groups = {"id": i, "ood": ~i, "all": d.y > 0, "clean (without old ID)": ~old_id, "id new": i & ~old_id, "old ID (6)": old_id, "old OOD (5)": o5}
    out = {}
    for k, mask in groups.items():
        s, y = d[mask], d.y[mask].to_numpy()
        out[k] = {}
        print(f"\n{k} n={len(s)}")
        for m in SHOW:
            p = s[m].to_numpy()
            r, q = rmse_ci(y, p), paired(y, s.gyroflow.to_numpy(), p)
            out[k][m] = r | {"bias": float((p - y).mean()), "gyroflow_vs": q}
            print(f"  {m:15s} {r['rmse']:5.1f} [{r['ci_low']:.0f},{r['ci_high']:.0f}] bias {(p - y).mean():+6.1f} | gyroflow minus this {q['rmse_diff']:+5.1f} [{q['diff_ci_low']:.1f},{q['diff_ci_high']:.1f}] w{q['wilcoxon_p']:.2g}")
        for a, b in (("gyroflow", "pick"), ("gyroflow", "gyroswin_large")):
            avg = (s[a] + s[b]) / 2
            print(f"  mean of {a} + {b}: {rmse(avg, y):.1f}, error correlation {np.corrcoef(s[a] - y, s[b] - y)[0, 1]:.2f}")
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
