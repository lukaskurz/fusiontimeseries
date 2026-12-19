"""Experiment thesis_v6_retrieval: better retrieval from linear data (model-free + t = 0 Chronos-2).

    uv run --no-sync python -m fusiontimeseries.thesis.run_retrieval_v6 [--no-tsfm]

Hyperparameters are chosen by leave-one-out on the train split only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fusiontimeseries.benchmarking.few_shot.rerun_ksweep import chronos2_predict_from_pipeline, make_chronos2_pipeline
from fusiontimeseries.thesis.data import DATA_DIR, Simulation, load_simulations
from fusiontimeseries.thesis.quasilinear import fit_scale, q_ql_raw
from fusiontimeseries.thesis.run_h1_retrieval import HORIZON, SIBLING_PARAMS, TAIL, _device, is_sibling
from fusiontimeseries.thesis.run_h2_t0 import forecast_t0
from fusiontimeseries.thesis.run_ql_baseline import hardware
from fusiontimeseries.thesis.stats import paired, rmse_ci

OUT = Path(__file__).resolve().parents[3] / "results" / "thesis_v6_retrieval"
K_TSFM = 5
K_GRID = (3, 5, 7, 10, 15)
W_GRID = (0.0, 0.5, 1.0, 2.0)
MIN_Q = 1.0


def blocks(s: Simulation, ql_raw: float) -> dict[str, np.ndarray]:
    return {
        "gamma": np.nan_to_num(s.lin_gamma, nan=0.0),
        "logw": np.log(np.clip(np.nan_to_num(s.lin_weight, nan=0.0), 1e-6, None)),
        "logql": np.array([np.log(max(ql_raw, 1e-6))]),
        "params": np.array([s.params[k] for k in SIBLING_PARAMS]),
    }


class Space:
    """Standardized feature blocks; distance = sqrt(sum_b w_b * ||Δ_b||^2 / dim_b)."""

    def __init__(self, train_feats: list[dict[str, np.ndarray]]):
        self.mu = {b: np.mean([f[b] for f in train_feats], 0) for b in train_feats[0]}
        self.sd = {b: np.std([f[b] for f in train_feats], 0) + 1e-9 for b in train_feats[0]}

    def z(self, f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {b: (f[b] - self.mu[b]) / self.sd[b] for b in f}

    @staticmethod
    def dist(zq: dict, zp: list[dict], w: dict[str, float]) -> np.ndarray:
        d = np.zeros(len(zp))
        for b, wb in w.items():
            if wb:
                m = np.stack([p[b] for p in zp])
                d += wb * np.sum((m - zq[b]) ** 2, 1) / m.shape[1]
        return np.sqrt(d)


def ql_local(q_raw: float, nb_qbar: np.ndarray, nb_raw: np.ndarray, c_global: float) -> float:
    """Q_QL scaled by the neighbours' own Q-bar / Q_QL ratio (turbulent neighbours only)."""
    m = (nb_qbar > MIN_Q) & (nb_raw > 0)
    c = float(np.exp(np.mean(np.log(nb_qbar[m] / nb_raw[m])))) if m.any() else c_global
    return c * q_raw


def predict_all(q_idx, pool_idx, Z, qbar, raw, c_global, w, k, gamma_w):
    """Model-free predictions for one query given an allowed pool."""
    zq, zp = Z[q_idx], [Z[i] for i in pool_idx]
    pq, pr = qbar[pool_idx], raw[pool_idx]
    nb_g = np.argsort(Space.dist(zq, zp, gamma_w), kind="stable")[:k]
    nb_c = np.argsort(Space.dist(zq, zp, w), kind="stable")[:k]
    return {
        "knn_gamma": float(pq[nb_g].mean()),
        "knn_combo": float(pq[nb_c].mean()),
        "ql_local": ql_local(raw[q_idx], pq[nb_g], pr[nb_g], c_global),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tsfm", action="store_true")
    args = ap.parse_args()
    t0, c0 = time.perf_counter(), time.process_time()

    sims = load_simulations("adiabatic")
    raw = np.array([q_ql_raw(s) for s in sims])
    qbar = np.array([s.qbar for s in sims])
    split = np.array([s.split for s in sims])
    tr = np.where(split == "train")[0]
    c_global = fit_scale(raw[tr], qbar[tr])
    space = Space([blocks(sims[i], raw[i]) for i in tr])
    Z = [space.z(blocks(s, r)) for s, r in zip(sims, raw)]
    gamma_w = {"gamma": 1.0}

    def allowed(i: int) -> list[int]:
        return [j for j in tr if not is_sibling(sims[j], sims[i])]

    # --- train LOO: pick k for knn_gamma / ql_local, and (k, block weights) for knn_combo
    allowed_tr = {i: allowed(i) for i in tr}
    loo = {}
    for k in K_GRID:
        pg, pl = [], []
        for i in tr:
            p = predict_all(i, allowed_tr[i], Z, qbar, raw, c_global, gamma_w, k, gamma_w)
            pg.append(p["knn_gamma"]), pl.append(p["ql_local"])
        loo[("knn_gamma", k)] = float(np.sqrt(np.mean((np.array(pg) - qbar[tr]) ** 2)))
        loo[("ql_local", k)] = float(np.sqrt(np.mean((np.array(pl) - qbar[tr]) ** 2)))
    k_gamma = min(K_GRID, key=lambda k: loo[("knn_gamma", k)])
    k_local = min(K_GRID, key=lambda k: loo[("ql_local", k)])
    best_combo, best_rmse = None, np.inf
    for k, ws in itertools.product(K_GRID, itertools.product(W_GRID, repeat=4)):
        if not any(ws):
            continue
        w = dict(zip(("gamma", "logw", "logql", "params"), ws))
        p = [predict_all(i, allowed_tr[i], Z, qbar, raw, c_global, w, k, gamma_w)["knn_combo"] for i in tr]
        r = float(np.sqrt(np.mean((np.array(p) - qbar[tr]) ** 2)))
        if r < best_rmse:
            best_combo, best_rmse = (k, w), r
    k_combo, w_combo = best_combo
    print(f"LOO picks: knn_gamma k={k_gamma}, ql_local k={k_local}, knn_combo k={k_combo} w={w_combo}", flush=True)

    # --- test: model-free
    rows = []
    test = [i for i in range(len(sims)) if split[i] in ("test_id", "test_ood")]
    for i in test:
        al = allowed(i)
        g = predict_all(i, al, Z, qbar, raw, c_global, gamma_w, k_gamma, gamma_w)["knn_gamma"]
        c = predict_all(i, al, Z, qbar, raw, c_global, w_combo, k_combo, gamma_w)["knn_combo"]
        loc = predict_all(i, al, Z, qbar, raw, c_global, gamma_w, k_local, gamma_w)["ql_local"]
        g5 = predict_all(i, al, Z, qbar, raw, c_global, gamma_w, K_TSFM, gamma_w)["knn_gamma"]
        rows.append(
            {"name": sims[i].name, "split": split[i], "qbar": qbar[i], "knn_gamma": g, "knn_gamma_k5": g5,
             "knn_combo": c, "ql_local": loc, "ql_global": c_global * raw[i]}
        )
    df = pd.DataFrame(rows)

    # --- test: t = 0 Chronos-2 with level-proxy retrieval (and oracle for reference)
    n_calls = 0
    if not args.no_tsfm:
        predict = chronos2_predict_from_pipeline(make_chronos2_pipeline(_device()), "mean")
        # tsfm_level_proxy_combo was added after seeing that knn_combo is the best model-free OOD predictor (post hoc).
        for col, target in (("tsfm_level_proxy", "ql_local"), ("tsfm_level_proxy_combo", "knn_combo"), ("tsfm_oracle", "qbar")):
            preds = []
            for i, r in zip(test, rows):
                al = [j for j in allowed(i) if len(sims[j].qi) >= HORIZON]
                lvl = np.log(max(r[target], 1e-6))
                order = np.argsort(np.abs(np.log(np.clip(qbar[al], 1e-6, None)) - lvl), kind="stable")[:K_TSFM]
                picked = [sims[al[j]] for j in order[::-1]]
                pred = forecast_t0(predict, [p.qi[:HORIZON] for p in picked])
                preds.append(float(np.mean(pred[-TAIL:])))
                n_calls += 5
            df[col] = preds
            print(f"{col} done ({time.perf_counter() - t0:.0f} s)", flush=True)

    # --- summary
    res = {"loo_train_rmse": {f"{m}_k{k}": v for (m, k), v in loo.items()},
           "picks": {"k_gamma": k_gamma, "k_local": k_local, "k_combo": k_combo, "w_combo": w_combo,
                     "loo_combo_rmse": best_rmse, "c_global": c_global}}
    preds = [c for c in df.columns if c not in ("name", "split", "qbar")]
    for sp, g in df.groupby("split"):
        y = g.qbar.to_numpy()
        res[sp] = {c: rmse_ci(y, g[c].to_numpy()) for c in preds}
        res[sp]["paired_vs_knn_gamma_k5"] = {
            c: paired(y, g[c].to_numpy(), g.knn_gamma_k5.to_numpy()) for c in preds if c != "knn_gamma_k5"
        }
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    res["runtime"] = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "mean_cpu_load_cores": round(cpu / wall, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
                      "model_calls": n_calls}
    res["hardware"] = hardware() | {"device": _device()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    df.to_csv(DATA_DIR / "results" / "thesis_v6_retrieval.csv", index=False)
    for sp in ("test_id", "test_ood"):
        print("==", sp)
        for c in preds:
            r = res[sp][c]
            p = res[sp]["paired_vs_knn_gamma_k5"].get(c)
            print(f"  {c:18s} {r['rmse']:6.1f} [{r['ci_low']:.1f},{r['ci_high']:.1f}]"
                  + (f" | vs knn_gamma_k5 d={p['rmse_diff']:+.1f} [{p['diff_ci_low']:.1f},{p['diff_ci_high']:.1f}] bp={p['bootstrap_p']:.3f} wp={p['wilcoxon_p']:.3g}" if p else ""))
    print(res["runtime"])


if __name__ == "__main__":
    main()
