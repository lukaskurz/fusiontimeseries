"""Regenerate the report's ladder and ICF figures WITH standard-error bars.

Reads the committed result JSONs of the fusiontimeseries repo (RMSE and
se_rmse as written by ``rmse_with_standard_error``), so every plotted number
and every error bar is pulled from committed results. Paper baselines (GPR,
GyroSwin-1B) are the published values from Paischer et al. (2025), Table 2.

Usage:  python3 figures/make_report_figures.py [path-to-fusiontimeseries]  (default: this repo)
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT = Path(__file__).parent

BLUE, ORANGE, GRAY = "#1f77b4", "#e08214", "#7f7f7f"


def load_cell(directory: str, fragment: str):
    """Return (id_rmse, id_se, ood_rmse, ood_se) of the unique JSON whose
    file name contains ``fragment``."""
    hits = [
        p
        for p in sorted((RESULTS / directory).glob("*.json"))
        if fragment in p.name
    ]
    assert len(hits) == 1, f"{fragment!r} in {directory}: {len(hits)} matches"
    d = json.loads(hits[0].read_text())
    i, o = d["in_distribution"], d["out_of_distribution"]
    return i["rmse"], i["se_rmse"], o["rmse"], o["se_rmse"]


# ---------------------------------------------------------------- ladder ---
LADDER = [  # (label, directory, filename fragment) — mean decoding rungs
    ("Chronos-2 zero-shot", "few_shot_v6_finetuned",
     "chronos-2_zeroshot__shared-mean_k0"),
    ("+ ICL, shape (mmr_euclid k=5)", "few_shot_v6_finetuned",
     "chronos-2_mmr_euclid__shared-mean_k5"),
    ("+ ICL, level (ctx_level k=5)", "few_shot_v6_finetuned",
     "chronos-2_ctx_level__shared-mean_k5"),
    ("finetuned (BilinearLoRA), k=0", "few_shot_v6_finetuned",
     "bilinear-ft_zeroshot__shared-mean_k0"),
    ("finetuned + ICL, shape", "few_shot_v6_finetuned",
     "bilinear-ft_mmr_euclid__shared-mean_k5"),
    ("finetuned + ICL, level", "few_shot_v6_finetuned",
     "bilinear-ft_ctx_level__shared-mean_k5"),
    ("finetuned + ICL, shape @512", "few_shot_v6_finetuned",
     "bilinear-ft_mmr_euclid__shared-mean-win512_k5"),
    ("finetuned + ICL, level @512", "few_shot_v6_finetuned",
     "bilinear-ft_ctx_level__shared-mean-win512_k5"),
    ("finetuned + oracle_tail k=10 (cheats)", "few_shot_v6_finetuned",
     "bilinear-ft_oracle_tail__shared-mean_k10"),
]
PAPER = [  # published reference rungs: (label, id, id_se, ood, ood_se)
    ("GPR (paper baseline)", 43.82, 10.84, 59.28, 17.55),
    ("GyroSwin-1B (paper)", 18.35, 1.56, 26.43, 9.49),
]


def make_ladder():
    rungs = [(lbl, *load_cell(d, frag)) for lbl, d, frag in LADDER]
    rows = ([("GPR (paper baseline)", *PAPER[0][1:])] + rungs
            + [("GyroSwin-1B (paper)", *PAPER[1][1:])])
    labels = [r[0] for r in rows]
    colors = [GRAY if "(paper" in lbl else ORANGE if "cheats" in lbl else BLUE
              for lbl in labels]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (vi, si) in zip(axes, [(1, 2), (3, 4)]):
        vals = [r[vi] for r in rows]
        errs = [r[si] for r in rows]
        y = range(len(rows))[::-1]
        ax.barh(y, vals, xerr=errs, color=colors, height=0.62,
                error_kw=dict(ecolor="#333333", capsize=3, lw=1.2))
        for yy, v, e in zip(y, vals, errs):
            ax.text(v + e + 1.5, yy, f"{v:.1f}", va="center", fontsize=9)
        ax.set_yticks(list(y), labels)
        ax.set_xlabel(r"tail-$\bar{Q}$ RMSE $\downarrow$")
        ax.set_xlim(0, max(v + e for v, e in zip(vals, errs)) * 1.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_title("ID (n=6)")
    axes[1].set_title("OOD (n=5)")
    fig.tight_layout()
    fig.savefig(OUT / "adaptation_ladder_se.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------- decoding ---
# The point forecast read off the predicted quantiles, for the three
# configurations the pool calibration of Methods 2.4 covers. Benchmark RMSEs
# are recomputed from the committed per-trace dumps of the calibration sweep,
# so median / mean / calibrated all come from one file.
CALIB = (REPO / "results" / "few_shot_v8_calibration"
         / "decoding_calibration.jsonl")
DECODE_MODELS = [  # (key in the dump, label)
    ("chronos2", "Chronos-2"),
    ("chronos_bolt", "Chronos-Bolt-Tiny"),
    ("tirex", "TiRex"),
    ("timesfm", "TimesFM-2.5"),
    ("ft_chronos2", "finetuned Chronos-2"),
]
DECODE_CONFIGS = [  # (strategy key, label, the pick the calibration selected)
    ("zeroshot", "zero-shot",
     {"chronos2": "q0.80", "chronos_bolt": "q0.80", "tirex": "q0.70",
      "timesfm": "q0.80", "ft_chronos2": "q0.50"}),
    ("mmr_euclid", "shape ICL $k$=5",
     {"chronos2": "q0.60", "chronos_bolt": "mean", "tirex": "q0.60",
      "timesfm": "q0.60", "ft_chronos2": "q0.50"}),
    ("ctx_level", "level ICL $k$=5",
     {"chronos2": "q0.60", "chronos_bolt": "q0.50", "tirex": "q0.60",
      "timesfm": "q0.60", "ft_chronos2": "q0.50"}),
]


def decode_rmse():
    """Benchmark RMSE per (model, strategy, spec, split) from the dump."""
    import collections
    import math
    sq = collections.defaultdict(list)
    with CALIB.open() as fh:
        for line in fh:
            r = json.loads(line)
            if r["evalset"] != "benchmark":
                continue
            key = (r["model"], r["strategy"], r["spec"], r["split"])
            sq[key].append((r["true_tail"] - r["pred_tail"]) ** 2)
    return {k: math.sqrt(sum(v) / len(v)) for k, v in sq.items()}


def make_decoding():
    rmse = decode_rmse()
    rows = []  # (label, pick, id_median, id_calib, ood_median, ood_calib)
    for strat, slabel, picks in DECODE_CONFIGS:
        for mkey, mlabel in DECODE_MODELS:
            pick = picks[mkey]
            rows.append((
                f"{mlabel}, {slabel}",
                "median" if pick == "q0.50" else pick.replace("q", "$q_{") + "}$"
                if pick != "mean" else "mean",
                rmse[(mkey, strat, "q0.50", "id")],
                rmse[(mkey, strat, pick, "id")],
                rmse[(mkey, strat, "q0.50", "ood")],
                rmse[(mkey, strat, pick, "ood")],
            ))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    y = list(range(len(rows)))[::-1]
    for ax, (im, ic), title in zip(axes, [(2, 3), (4, 5)],
                                   ["ID (n=6)", "OOD (n=5)"]):
        for yy, r in zip(y, rows):
            a, b = r[im], r[ic]
            if abs(b - a) <= 0.05:      # the calibration kept the median
                col = "#555555"
            else:
                col = BLUE if b < a else ORANGE
            ax.plot([a, b], [yy, yy], color=GRAY, lw=1.4, zorder=1)
            ax.scatter([a], [yy], s=34, color=GRAY, zorder=2)
            ax.scatter([b], [yy], s=48, color=col, zorder=3)
            ax.text(max(a, b) + 2.5, yy, f"{b:.1f}", va="center", fontsize=8.5)
        ax.set_yticks(y, [r[0] for r in rows], fontsize=9)
        ax.set_xlabel(r"tail-$\bar{Q}$ RMSE $\downarrow$")
        ax.set_title(title)
        ax.set_xlim(0, max(max(r[2], r[3], r[4], r[5]) for r in rows) * 1.16)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
        for k in (5, 10):  # separate the three configuration blocks
            ax.axhline(len(rows) - k - 0.5, color="#cccccc", lw=0.8)
    # the selected decoding, printed once next to the ID panel
    for yy, r in zip(y, rows):
        axes[0].text(-0.02, yy, r[1], transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", fontsize=8, color="#555555")
    axes[0].tick_params(axis="y", pad=44)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=GRAY, label="median decoding"),
        plt.Line2D([], [], marker="o", ls="", color=BLUE,
                   label="calibrated, lower error"),
        plt.Line2D([], [], marker="o", ls="", color=ORANGE,
                   label="calibrated, higher error"),
        plt.Line2D([], [], marker="o", ls="", color="#555555",
                   label="calibration keeps the median"),
    ]
    axes[1].legend(handles=handles, loc="lower right", fontsize=8.5,
                   frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "decoding_calibration.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------- ICF curve ---
ICF = [  # (label, color, marker, linestyle, directory, fragment-template)
    ("ICF-level", BLUE, "o", "-", "few_shot_v9_icl",
     ["icf-level_zeroshot__shared-mean-win2048_k0",
      "icf-level_ctx_level__shared-mean-win2048_k5",
      "icf-level_ctx_level__shared-mean-win2048_k10"]),
    ("ICF-random (control)", ORANGE, "s", "--", "few_shot_v9_icl",
     ["icf-random_zeroshot__shared-mean-win2048_k0",
      "icf-random_ctx_level__shared-mean-win2048_k5",
      "icf-random_ctx_level__shared-mean-win2048_k10"]),
    ("finetuned, single-trace (inherited ICL)", GRAY, "^", ":",
     "few_shot_v6_finetuned",
     ["bilinear-ft_zeroshot__shared-mean_k0",
      "bilinear-ft_ctx_level__shared-mean_k5",
      "bilinear-ft_ctx_level__shared-mean_k10"]),
]
KS = [0, 5, 10]


def make_icf():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for label, color, marker, ls, d, frags in ICF:
        cells = [load_cell(d, f) for f in frags]
        for ax, (vi, si) in zip(axes, [(0, 1), (2, 3)]):
            vals = [c[vi] for c in cells]
            errs = [c[si] for c in cells]
            ax.errorbar(KS, vals, yerr=errs, label=label, color=color,
                        marker=marker, ls=ls, capsize=3, lw=1.6, ms=6)
    for ax, ttl in zip(axes, ["ID (n=6)", "OOD (n=5)"]):
        ax.set_title(ttl)
        ax.set_xlabel("k (demonstrations, ctx_level retrieval)")
        ax.set_xticks(KS)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"tail-$\bar{Q}$ RMSE $\downarrow$")
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle("In-context finetuning: demonstration-dependence under realistic "
                 "retrieval  (error bars: ±1 SE)", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "icf_kcurve_se.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------- selection curves ---
MODELS = [  # (file prefix, panel title)
    ("NX-AI_TiRex", "TiRex"),
    ("amazon_chronos-2", "Chronos-2"),
    ("amazon_chronos-bolt-tiny", "Chronos-Bolt-Tiny"),
    ("google_timesfm-2.5-200m-pytorch", "TimesFM-2.5"),
]
STRATEGIES = [  # (slug, label, color, marker, linestyle)
    ("op_knn", "op_knn", "#1f77b4", "s", "-"),
    ("ctx_euclid", "ctx_euclid", "#e08214", "^", "-"),
    ("ctx_dtw", "ctx_dtw", "#2ca02c", "v", "-"),
    ("ctx_growth", "ctx_growth", "#9467bd", "D", "-"),
    ("mmr_euclid", "mmr_euclid", "#8c564b", "P", "-"),
    ("oracle_tail", "oracle_tail (cheating)", "#d62728", "*", "--"),
]
SEL_KS = [1, 3, 5, 10]
# Model-free kNN-copy (k=5) reference; committed in README / level_matching.md
# (baselines are computed in-memory by analyze_selection.py, not saved as JSON).
KNN_COPY = {"id": 34.98, "ood": 39.54}


def load_sel(fragment: str):
    """Selection-grid cell -> dict with rmse and (for random) seed std."""
    hits = [
        p
        for p in sorted((RESULTS / "few_shot_v2_selection").glob("*.json"))
        if fragment in p.name
    ]
    assert len(hits) == 1, f"{fragment!r}: {len(hits)} matches"
    d = json.loads(hits[0].read_text())
    return {
        "id": d["in_distribution"]["rmse"],
        "id_std": d["in_distribution"].get("rmse_std_seeds"),
        "ood": d["out_of_distribution"]["rmse"],
        "ood_std": d["out_of_distribution"].get("rmse_std_seeds"),
    }


def make_selection():
    fig, axes = plt.subplots(4, 2, figsize=(10.5, 11.5))
    for row, (prefix, title) in enumerate(MODELS):
        zero = load_sel(f"{prefix}_zeroshot_k0_")
        rand = [load_sel(f"{prefix}_random_k{k}_") for k in SEL_KS]
        for col, split in enumerate(["id", "ood"]):
            ax = axes[row][col]
            plotted = []  # values that define the y-range (zero-shot excluded)

            # random reference: mean line + ±1 std band over 20 seeds
            rv = [c[split] for c in rand]
            rs = [c[f"{split}_std"] for c in rand]
            ax.plot(SEL_KS, rv, color="#444444", marker="o", lw=2.2,
                    label="random (20 seeds)", zorder=3)
            ax.fill_between(SEL_KS, [v - s for v, s in zip(rv, rs)],
                            [v + s for v, s in zip(rv, rs)],
                            color="#bbbbbb", alpha=0.45,
                            label=r"random $\pm$1 std", zorder=1)
            plotted += [v - s for v, s in zip(rv, rs)]
            plotted += [v + s for v, s in zip(rv, rs)]

            for slug, label, color, marker, ls in STRATEGIES:
                vals = [load_sel(f"{prefix}_{slug}_k{k}_")[split] for k in SEL_KS]
                ax.plot(SEL_KS, vals, color=color, marker=marker, ls=ls,
                        lw=1.4, ms=5, label=label, zorder=2)
                plotted += vals

            # kNN-copy baseline (near the data, stays an in-range line)
            ax.axhline(KNN_COPY[split], color="black", ls="-.", lw=1.1,
                       label="kNN-copy k=5")
            plotted.append(KNN_COPY[split])

            # data-driven limits; zero-shot is far above -> annotate, don't plot
            lo, hi = min(plotted), max(plotted)
            pad = 0.06 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
            ax.annotate(f"zero-shot k=0: {zero[split]:.1f} (off-scale)",
                        xy=(0.98, 0.96), xycoords="axes fraction",
                        ha="right", va="top", fontsize=8, color="#666666")

            ax.set_title(f"{title} — {split.upper()}", fontsize=10)
            ax.set_xticks(SEL_KS)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.25)
            if col == 0:
                ax.set_ylabel(r"tail-$\bar{Q}$ RMSE $\downarrow$")
            if row == 3:
                ax.set_xlabel("k (examples)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Few-shot example selection: random vs retrieval vs oracle "
                 "(per-example z-scoring)", y=0.995)
    fig.tight_layout(rect=(0, 0.035, 1, 0.98))
    fig.savefig(OUT / "selection_zoom.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------- appendix: forecast vs truth ---
# Phase-7 mechanism dumps: full 266-step forecast trajectories (first 80 steps
# are the copied ground-truth context) for the headline configurations.
MECH_DIR = "few_shot_v7_mechanism"
MECH_SETTINGS = [  # (row label, filename fragment) — all mean decoding
    ("Chronos-2\nzero-shot", "chronos-2_zeroshot__shared-mean_k0"),
    ("Chronos-2\n+ ICL (mmr k=5)", "chronos-2_mmr_euclid__shared-mean_k5"),
    ("finetuned\nk=0", "bilinear-ft_zeroshot__shared-mean_k0"),
    ("finetuned + ICL\n(mmr k=5 @512)", "bilinear-ft_mmr_euclid__shared-mean-win512_k5"),
    ("finetuned + oracle\nk=10 (cheats)", "bilinear-ft_oracle_tail__shared-mean_k10"),
]
# Two ID + two OOD traces spanning the saturation-level range of each split.
MECH_TRACES = {
    "id": [("iteration_8_ifft", "ID trace 8"),
           ("iteration_148_ifft", "ID trace 148")],
    "ood": [("ood_iteration_0_ifft_realpotens", "OOD trace 0"),
            ("ood_iteration_3_ifft_realpotens", "OOD trace 3")],
}
CTX, TAIL = 80, 80  # context length / scored tail length


def load_mech(fragment: str):
    hits = [
        p
        for p in sorted((RESULTS / MECH_DIR).glob("*.json"))
        if fragment in p.name
    ]
    assert len(hits) == 1, f"{fragment!r}: {len(hits)} matches"
    d = json.loads(hits[0].read_text())
    return d["per_seed"][0]["forecasts"], d["ground_truths"]


def make_forecast_appendix():
    for split, traces in MECH_TRACES.items():
        n_rows, n_cols = len(MECH_SETTINGS), len(traces)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(10.5, 10.5),
                                 sharex=True)
        for r, (row_label, fragment) in enumerate(MECH_SETTINGS):
            forecasts, truths = load_mech(fragment)
            for c, (key, trace_label) in enumerate(traces):
                ax = axes[r][c]
                truth, pred = truths[key], forecasts[key]
                t = range(len(truth))
                n = len(truth)
                ax.axvspan(0, CTX, color="#000000", alpha=0.06)
                ax.axvspan(n - TAIL, n, color="#e08214", alpha=0.08)
                ax.plot(t, truth, color="#333333", lw=1.0, label="ground truth")
                ax.plot(range(CTX, n), pred[CTX:], color=BLUE, lw=1.3,
                        label="forecast")
                ax.axvline(CTX, color="#888888", lw=0.8, ls=":")
                qt = sum(truth[-TAIL:]) / TAIL
                qp = sum(pred[-TAIL:]) / TAIL
                ax.annotate(
                    rf"$\bar{{Q}}$: true {qt:.1f} / pred {qp:.1f}",
                    xy=(0.98, 0.06), xycoords="axes fraction",
                    ha="right", va="bottom", fontsize=8, color="#444444")
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(alpha=0.2)
                if r == 0:
                    ax.set_title(trace_label, fontsize=10)
                if c == 0:
                    ax.set_ylabel(row_label, fontsize=8.5)
                if r == n_rows - 1:
                    ax.set_xlabel("timestep")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9,
                   frameon=False, bbox_to_anchor=(0.5, -0.005))
        fig.suptitle(
            f"Forecast trajectories vs. ground truth — {split.upper()} traces "
            "(gray span: 80-step context; orange span: scored tail)",
            y=0.995, fontsize=11)
        fig.tight_layout(rect=(0, 0.03, 1, 0.985))
        fig.savefig(OUT / f"forecast_vs_truth_{split}.png", dpi=200,
                    bbox_inches="tight")
        plt.close(fig)


# ------------------------------------- appendix: picked-example similarity ---
# Which pool traces each retriever picked is recorded per query in every
# result JSON (per_seed[*].example_ids, raw simulation ids); the pool traces
# themselves are the [::3] subsample of data/flux/raw/fluxes_<id>.dat (col 1).
import numpy as np

RAW_DIR_NAME = "data/flux/raw"
V6 = "few_shot_v6_finetuned"
PICK_STRATEGIES = [  # (label, fragment, color, marker) — ft grid, mean decoding
    ("random k=10", "bilinear-ft_random__shared-mean_k10", "#7f7f7f", "o"),
    ("mmr_euclid k=5 (shape)", "bilinear-ft_mmr_euclid__shared-mean_k5",
     "#e08214", "^"),
    ("ctx_level k=5 (level)", "bilinear-ft_ctx_level__shared-mean_k5",
     "#1f77b4", "s"),
    ("mmr_level k=5 (hybrid)", "bilinear-ft_mmr_level__shared-mean_k5",
     "#9467bd", "D"),
    ("oracle_tail k=10 (cheats)", "bilinear-ft_oracle_tail__shared-mean_k10",
     "#d62728", "*"),
]
PICK_QUERIES = [("iteration_8_ifft", "ID trace 8"),
                ("ood_iteration_3_ifft_realpotens", "OOD trace 3")]


def load_pool_trace(raw_id: int):
    """Pool trace: [::3] subsample of the raw energy-flux column."""
    data = np.loadtxt(REPO / RAW_DIR_NAME / f"fluxes_{raw_id}.dat")
    return data[::3, 1]


def load_example_ids(fragment: str, seed: int = 42):
    hits = [p for p in sorted((RESULTS / V6).glob("*.json")) if fragment in p.name]
    assert len(hits) == 1, f"{fragment!r}: {len(hits)} matches"
    d = json.loads(hits[0].read_text())
    per_seed = d["per_seed"]
    entry = next((s for s in per_seed if s["seed"] == seed), per_seed[0])
    return entry["example_ids"]


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def make_example_similarity():
    _, truths = load_mech(MECH_SETTINGS[0][1])  # benchmark ground truths

    # -- B1: the picked example traces vs. the query trace (qualitative) -----
    fig, axes = plt.subplots(len(PICK_STRATEGIES), len(PICK_QUERIES),
                             figsize=(10.5, 12), sharex=True)
    for r, (label, fragment, color, _) in enumerate(PICK_STRATEGIES):
        ids = load_example_ids(fragment)
        for c, (qkey, qlabel) in enumerate(PICK_QUERIES):
            ax = axes[r][c]
            truth = np.asarray(truths[qkey])
            lvls = []
            for eid in ids[qkey]:
                ex = load_pool_trace(eid)
                ax.plot(ex, color=color, lw=0.8, alpha=0.55)
                lvls.append(abs(ex[-TAIL:].mean() - truth[-TAIL:].mean()))
            ax.plot(truth, color="#111111", lw=1.6, label="query (truth)")
            ax.axvline(CTX, color="#888888", lw=0.8, ls=":")
            ax.annotate(
                rf"median $|\Delta$level$|$: {np.median(lvls):.1f}",
                xy=(0.98, 0.04), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=8, color="#444444")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.2)
            if r == 0:
                ax.set_title(qlabel, fontsize=10)
            if c == 0:
                ax.set_ylabel(label.replace(" (", "\n("), fontsize=8.5)
            if r == len(PICK_STRATEGIES) - 1:
                ax.set_xlabel("timestep")
    fig.suptitle("Which examples the retrievers pick (colored: picked pool "
                 "traces; black: query; dotted: 80-step context boundary)",
                 y=0.995, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT / "icl_examples_traces.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # -- B2: shape vs. level similarity of every picked example (quantitative)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    split_keys = {
        "ID (6 queries)": [k for k in truths if not k.startswith("ood")],
        "OOD (5 queries)": [k for k in truths if k.startswith("ood")],
    }
    for label, fragment, color, marker in PICK_STRATEGIES:
        ids = load_example_ids(fragment)
        for ax, (_, qkeys) in zip(axes, split_keys.items()):
            xs, ys = [], []
            for qkey in qkeys:
                truth = np.asarray(truths[qkey])
                qctx = zscore(truth[:CTX])
                for eid in ids[qkey]:
                    ex = load_pool_trace(eid)
                    xs.append(float(np.linalg.norm(zscore(ex[:CTX]) - qctx)))
                    ys.append(abs(ex[-TAIL:].mean() - truth[-TAIL:].mean()))
            ax.scatter(xs, ys, color=color, marker=marker, s=26, alpha=0.65,
                       label=label, edgecolors="none")
    for ax, title in zip(axes, split_keys):
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("context shape distance (z-scored Euclidean)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, which="both")
    axes[0].set_ylabel(r"$|$example tail level $-$ query tail level$|$")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Similarity of the picked examples to their query: shape vs. "
                 "level (one point per picked example)", y=1.0, fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "icl_examples_similarity.png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------- mechanism (Sec. 4.3) ---
# Level term vs fluctuation term, recomputed from the committed Phase-7
# forecast dumps. The tail MSE splits exactly (Setup Eq. 2) into
#   mean((yhat-y)^2) = b^2 + e_fluc^2,  b = mean(yhat) - mean(y).
# sqrt(mean b^2) IS the benchmark tail-Qbar RMSE; sqrt(mean e_fluc^2) is the
# part the benchmark metric discards. load_decomp returns the chaos floor
# sigma_y*sqrt(2), the fluctuation error of a signal with the truth's
# statistics but no correlation to it. Only floor/sqrt(2) = sigma_y is drawn:
# that is what an exactly constant forecast scores, and it is the line the
# bars actually sit on. The floor itself is quoted in the report caption
# instead, since no configuration comes near it.
MECH_V7 = "few_shot_v7_mechanism"
TAIL = 80
DECOMP = [  # (label, filename fragment) — all shared scaling + mean decoding
    ("Chronos-2\nzero-shot", "amazon_chronos-2_zeroshot__shared-mean_k0"),
    ("Bolt\nzero-shot", "chronos-bolt-tiny_zeroshot__shared-mean_k0"),
    ("Chronos-2\nshape ICL", "amazon_chronos-2_mmr_euclid__shared-mean_k5"),
    ("Bolt\nshape ICL", "chronos-bolt-tiny_mmr_euclid__shared-mean_k10"),
    ("finetuned\n$k$=0", "bilinear-ft_zeroshot__shared-mean_k0"),
    ("finetuned\nrandom", "bilinear-ft_random__shared-mean_k10"),
    ("finetuned\nshape ICL", "bilinear-ft_mmr_euclid__shared-mean-win512_k5"),
    ("finetuned\noracle", "bilinear-ft_oracle_tail__shared-mean_k10"),
]


def load_decomp(fragment: str):
    """Return {split: (level_rmse, fluc_rmse, floor)} for one dumped run."""
    hits = [p for p in sorted((RESULTS / MECH_V7).glob("*.json"))
            if fragment in p.name]
    assert len(hits) == 1, f"{fragment!r}: {len(hits)} matches"
    d = json.loads(hits[0].read_text())
    truths = d["ground_truths"]
    out = {}
    for split, prefix in (("id", "iteration_"), ("ood", "ood_iteration_")):
        b2, e2, fl2 = [], [], []
        for entry in d["per_seed"]:
            for trace, fc in entry["forecasts"].items():
                is_ood = trace.startswith("ood_")
                if (split == "ood") != is_ood:
                    continue
                y = np.asarray(truths[trace], dtype=float)[-TAIL:]
                yh = np.asarray(fc, dtype=float)[-TAIL:]
                b = yh.mean() - y.mean()
                ef = ((yh - yh.mean()) - (y - y.mean()))
                b2.append(b ** 2)
                e2.append(float(np.mean(ef ** 2)))
                fl2.append(2.0 * float(np.var(y)))
        out[split] = (float(np.sqrt(np.mean(b2))), float(np.sqrt(np.mean(e2))),
                      float(np.sqrt(np.mean(fl2))))
    return out


def constant_at_true_level():
    """Reference configuration: predict the true tail mean at every step.

    Model-free and label-using, so not an achievable method. Level error is
    exactly zero by construction, and the fluctuation error is the truth's own
    standard deviation, which is where the dotted reference line sits.
    """
    truths = json.loads(
        sorted((RESULTS / MECH_V7).glob("*.json"))[0].read_text())["ground_truths"]
    out = {}
    for split in ("id", "ood"):
        b2, e2, fl2 = [], [], []
        for trace, series in truths.items():
            if (split == "ood") != trace.startswith("ood_"):
                continue
            y = np.asarray(series, dtype=float)[-TAIL:]
            yh = np.full(TAIL, y.mean())
            b2.append((yh.mean() - y.mean()) ** 2)
            e2.append(float(np.mean(((yh - yh.mean()) - (y - y.mean())) ** 2)))
            fl2.append(2.0 * float(np.var(y)))
        out[split] = (float(np.sqrt(np.mean(b2))), float(np.sqrt(np.mean(e2))),
                      float(np.sqrt(np.mean(fl2))))
    return out


def make_mechanism():
    data = [(lab, load_decomp(frag)) for lab, frag in DECOMP]
    data.append(("constant at\ntrue level", constant_at_true_level()))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), sharey=True)
    x = np.arange(len(data))
    w = 0.38
    for ax, split, title in ((axes[0], "id", "ID (6 traces)"),
                             (axes[1], "ood", "OOD (5 traces)")):
        lvl = [d[split][0] for _, d in data]
        flc = [d[split][1] for _, d in data]
        floor = float(np.mean([d[split][2] for _, d in data]))
        ax.bar(x - w / 2, lvl, w, color=ORANGE, label="level error  $\\sqrt{\\overline{b^2}}$")
        ax.bar(x + w / 2, flc, w, color=BLUE,
               label="fluctuation error  $\\sqrt{\\overline{e_{\\mathrm{fluc}}^2}}$")
        for xi, v in zip(x, lvl):
            if v < 0.5:  # exact zero draws no bar; say so explicitly
                ax.text(xi - w / 2, 1.0, "0", ha="center", va="bottom",
                        fontsize=8, color=ORANGE, fontweight="bold")
        ax.axhline(floor / np.sqrt(2), color=BLUE, ls=":", lw=1.2, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for lab, _ in data], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("flux units ($\\downarrow$)")
    axes[0].legend(fontsize=8.5, loc="upper right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT / "mechanism_decomposition_se.png", dpi=200)
    plt.close(fig)


# --------------------------------------------- level geometry (Sec. 4.4) ---
# Model-free. Pool construction mirrors create_example_pool: raw traces whose
# mean flux over the first and last 240 raw steps is >= 1.0, minus the six ID
# test simulations. Benchmark levels come from the committed benchmark JSON.
HORIZON, MIN_FLUX = 240, 1.0
ID_TEST_RAW = {8, 115, 131, 148, 235, 262}
BENCH_JSON = "data/flux/benchmark/flux_data.json"


def pool_levels():
    lv = []
    for raw_id in range(301):
        f = REPO / RAW_DIR_NAME / f"fluxes_{raw_id}.dat"
        if not f.exists() or raw_id in ID_TEST_RAW:
            continue
        col = np.loadtxt(f)[:, 1]
        if col[:HORIZON].mean() < MIN_FLUX or col[-HORIZON:].mean() < MIN_FLUX:
            continue
        lv.append(float(col[::3][-TAIL:].mean()))
    return np.array(lv)


def make_levels():
    pool = pool_levels()
    bench = json.loads((REPO / BENCH_JSON).read_text())
    sets = {}
    for split, key in (("ID", "in_distribution"), ("OOD", "out_of_distribution")):
        lv = np.array([float(np.mean(np.asarray(t, dtype=float)[-TAIL:]))
                       for t in bench[key].values()])
        sets[split] = (lv, np.array([np.min(np.abs(pool - v)) for v in lv]))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.5),
                             gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    counts, _, _ = ax.hist(pool, bins=34, color="0.85", edgecolor="0.65", lw=0.5)
    top = counts.max()
    # headroom: marker rows at 1.13/1.28, legend above them, nothing overlaps
    ax.set_ylim(0, top * 1.75)
    for split, color, y in (("ID", ORANGE, 1.13), ("OOD", BLUE, 1.28)):
        lv = sets[split][0]
        ax.hlines(top * y, lv.min(), lv.max(), color=color, lw=1.4, alpha=0.5)
        ax.plot(lv, [top * y] * len(lv), "v", color=color, ms=8, ls="none",
                label=f"{split} test ($n$={len(lv)}), sd {lv.std():.1f}, "
                      f"span {lv.min():.0f}\u2013{lv.max():.0f}")
    ax.set_xlabel("saturation level $\\bar{Q}$ (flux units)")
    ax.set_ylabel(f"pool traces ($n$={len(pool)})")
    ax.legend(fontsize=8.2, loc="upper center", ncol=2, framealpha=0.95,
              borderpad=0.5, columnspacing=1.4, handletextpad=0.4)
    ax.set_title("(a) test levels against the example pool", fontsize=10)

    ax = axes[1]
    for i, (split, color) in enumerate((("ID", ORANGE), ("OOD", BLUE))):
        tw = sets[split][1]
        ax.plot(np.full(len(tw), i) + np.linspace(-0.11, 0.11, len(tw)), tw,
                "o", color=color, ms=7)
        ax.hlines(np.median(tw), i - 0.22, i + 0.22, color=color, lw=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ID", "OOD"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_yscale("log")
    ax.set_ylabel("$|\\Delta$level$|$ to nearest pool trace")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_title("(b) the pool always holds a near twin", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "level_geometry.png", dpi=200)
    plt.close(fig)

    for split, (lv, tw) in sets.items():
        print(f"  {split}: n={len(lv)} sd={lv.std():.2f} "
              f"span {lv.min():.1f}-{lv.max():.1f} "
              f"twin median {np.median(tw):.3f} max {tw.max():.3f}")
    print(f"  pool n={len(pool)}")


if __name__ == "__main__":
    make_ladder()
    make_icf()
    make_selection()
    make_forecast_appendix()
    make_example_similarity()
    make_mechanism()
    make_levels()
    print("wrote", OUT / "adaptation_ladder_se.png")
    print("wrote", OUT / "icf_kcurve_se.png")
    print("wrote", OUT / "selection_zoom.png")
    print("wrote", OUT / "forecast_vs_truth_id.png")
    print("wrote", OUT / "forecast_vs_truth_ood.png")
    print("wrote", OUT / "icl_examples_traces.png")
    print("wrote", OUT / "icl_examples_similarity.png")
    print("wrote", OUT / "mechanism_decomposition_se.png")
    print("wrote", OUT / "level_geometry.png")
