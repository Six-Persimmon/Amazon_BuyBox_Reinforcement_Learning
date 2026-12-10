"""
Line figures and summary tables for the seller-level reset experiments
(exp10, exp11, exp12).  Added 2026-12-01.

    python analysis/viz_reset_exp10_12.py            # K = 30 slices
    python analysis/viz_reset_exp10_12.py --k 50

Reads the cached per-run summaries (analysis/run_summary.py), so it is cheap to
re-run after each download.

Figures -> analysis/figures/reset_exp10_12/
    exp10_delta_by_mu_K<K>.png        Delta vs mu, one panel per N: 3 rules vs 3 rules with reset
    exp10_cycle_share_K<K>.png        share of runs ending in a price cycle, same layout
    exp11_delta_by_mu_K<K>.png        N = 3: Delta vs mu for 0 / 1 / 2 / 3 reset-enabled sellers
    exp11_heatmaps_delta.png          N = 3: K x mu heatmap of Delta for each of the four markets
    exp12_delta_by_mu.png             reset to the top grid point vs reset to p^M (K = 30)

Tables  -> analysis/tables/
    exp10_cell_summary.csv            one row per (arm, N, mu, K), paired seeds only
    exp11_cell_summary.csv            one row per (arm, mu, K), with profits and rules by seller type
    exp12_cell_summary.csv            one row per (arm, N, mu)

exp11 arms r000 and r111 are not run separately: they are exp10's rnone and
rall at N = 3, run ids 0-29 (same seeds, identical configuration).
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))
sys.path.append(str(Path(__file__).resolve().parent))

from run_summary import load_run_summary, paired_runs

FIG_DIR = project_root / "analysis" / "figures" / "reset_exp10_12"
TAB_DIR = project_root / "analysis" / "tables"

# Fixed colour per arm (validated categorical order: blue, orange, aqua, yellow).
# Markers differ as well, so identity never rests on colour alone.
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
STYLE = {
    "rnone": dict(color="#2a78d6", marker="o", label="3 rules"),
    "rall": dict(color="#eb6834", marker="s", label="3 rules with reset"),
    "rallpm": dict(color="#1baf7a", marker="^", label="3 rules with reset to $p^M$"),
    "r000": dict(color="#2a78d6", marker="o", label="0 of 3 sellers with reset"),
    "r100": dict(color="#1baf7a", marker="^", label="1 of 3"),
    "r110": dict(color="#eda100", marker="D", label="2 of 3"),
    "r111": dict(color="#eb6834", marker="s", label="3 of 3"),
}
EXP11_ARMS = ["r000", "r100", "r110", "r111"]
CYCLE_TOL = 1e-6  # a run "cycles" if its lowest price is not constant over the evaluation window


def _style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)


def _line(ax, x, y, arm, **kw):
    st = STYLE[arm]
    ax.plot(x, y, color=st["color"], marker=st["marker"], markersize=6, linewidth=2,
            markeredgecolor="white", markeredgewidth=0.8, label=st["label"], **kw)


def _add_flags(df):
    df = df.copy()
    df["cycle"] = df["price_min_std"] > CYCLE_TOL
    df["all_match_last"] = df["nM_last"] == df["N"]
    df["all_undercut_last"] = df["nU_last"] == df["N"]
    return df


def _cells(df, by):
    return df.groupby(by, as_index=False).agg(
        n_runs=("run_id", "count"),
        delta=("delta", "mean"),
        delta_sd=("delta", "std"),
        cycle_share=("cycle", "mean"),
        all_match=("all_match_last", "mean"),
        all_undercut=("all_undercut_last", "mean"),
        floor_share=("floor_share", "mean"),
        avg_low_price=("price_min_mean", "mean"),
        episode=("episode", "mean"),
        eps_stop_median=("eps_stop", "median"),
        delta_reset=("delta_reset", "mean"),
        delta_plain=("delta_plain", "mean"),
        shareM_reset=("shareM_reset", "mean"),
        shareU_reset=("shareU_reset", "mean"),
        shareM_plain=("shareM_plain", "mean"),
        shareU_plain=("shareU_plain", "mean"),
    )


# --------------------------------------------------------------------------- exp10
def exp10(k):
    runs = _add_flags(paired_runs(load_run_summary("results_exp10"), "rnone", "rall"))
    if runs.empty:
        print("exp10: no paired runs yet.")
        return
    cells = _cells(runs, ["arm", "N", "mu", "K"])
    cells.round(4).to_csv(TAB_DIR / "exp10_cell_summary.csv", index=False)

    ns = sorted(cells["N"].unique())
    for metric, ylabel, fname in (
        ("delta", r"Normalized profit $\Delta$", f"exp10_delta_by_mu_K{k}.png"),
        ("cycle_share", "Share of runs ending in a price cycle", f"exp10_cycle_share_K{k}.png"),
    ):
        fig, axes = plt.subplots(1, len(ns), figsize=(2.6 * len(ns) + 0.6, 3.1), sharey=True)
        for ax, n in zip(np.atleast_1d(axes), ns):
            for arm in ("rnone", "rall"):
                c = cells[(cells["arm"] == arm) & (cells["N"] == n) & (cells["K"] == k)].sort_values("mu")
                _line(ax, c["mu"], c[metric], arm)
            ax.set_title(f"N = {n}", fontsize=11)
            ax.set_xlabel(r"$\mu$")
            ax.set_ylim(-0.03, 1.05)
            _style_axes(ax)
        np.atleast_1d(axes)[0].set_ylabel(ylabel)
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10,
                   bbox_to_anchor=(0.5, 1.07))
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"exp10: {len(runs) // 2} paired runs per arm, {cells[cells.arm == 'rall'].shape[0]} cells per arm")


# --------------------------------------------------------------------------- exp11
def load_exp11():
    ten = load_run_summary("results_exp10")
    ten = ten[(ten["N"] == 3) & (ten["run_id"] < 30) & ten["arm"].isin(["rnone", "rall"])].copy()
    ten["arm"] = ten["arm"].map({"rnone": "r000", "rall": "r111"})
    eleven = load_run_summary("results_exp11")
    eleven = eleven[eleven["arm"].isin(["r100", "r110"])]
    return _add_flags(pd.concat([ten, eleven], ignore_index=True))


def exp11(k):
    runs = load_exp11()
    cells = _cells(runs, ["arm", "mu", "K"])
    cells.round(4).to_csv(TAB_DIR / "exp11_cell_summary.csv", index=False)

    # lines at one K: Delta and cycle share
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for ax, metric, ylabel in (
        (axes[0], "delta", r"Normalized profit $\Delta$"),
        (axes[1], "cycle_share", "Share of runs ending in a price cycle"),
    ):
        for arm in EXP11_ARMS:
            c = cells[(cells["arm"] == arm) & (cells["K"] == k) & (cells["n_runs"] >= 30)].sort_values("mu")
            if not c.empty:
                _line(ax, c["mu"], c[metric], arm)
        ax.set_xlabel(r"$\mu$")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.03, 1.05)
        _style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(f"N = 3, K = {k}", y=1.12, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"exp11_delta_by_mu_K{k}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # K x mu heatmaps, one panel per market (same colour scale as the main heatmaps)
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), sharey=True)
    for ax, arm in zip(axes, EXP11_ARMS):
        c = cells[(cells["arm"] == arm) & (cells["n_runs"] >= 30)]
        if c.empty:
            ax.set_axis_off()
            continue
        pivot = c.pivot(index="K", columns="mu", values="delta").sort_index(ascending=False)
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlBu_r", vmin=0, vmax=1, ax=ax,
                    cbar=arm == EXP11_ARMS[-1], annot_kws={"size": 8})
        ax.set_title(f"{STYLE[arm]['label'].replace(' sellers with reset', '')} sellers with reset", fontsize=12)
        ax.set_xlabel(r"$\mu$")
        ax.set_ylabel("K" if arm == EXP11_ARMS[0] else "")
        ax.tick_params(axis="x", labelrotation=0, labelsize=9)
    fig.suptitle(r"Normalized profit $\Delta$, N = 3", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp11_heatmaps_delta.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("exp11 runs per arm:", runs.groupby("arm").size().to_dict())


# --------------------------------------------------------------------------- exp12
def exp12():
    pm = load_run_summary("results_exp12")
    if pm.empty:
        print("exp12: no data.")
        return
    ten = load_run_summary("results_exp10")
    key = ["N", "mu", "K", "run_id"]
    base = ten[ten["arm"] == "rall"].merge(pm[key], on=key)  # same cells and seeds as exp12
    runs = _add_flags(pd.concat([base, pm], ignore_index=True))
    cells = _cells(runs, ["arm", "N", "mu"])
    cells.round(4).to_csv(TAB_DIR / "exp12_cell_summary.csv", index=False)

    ns = sorted(cells["N"].unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(4.2 * len(ns), 3.3), sharey=True)
    for ax, n in zip(np.atleast_1d(axes), ns):
        for arm in ("rall", "rallpm"):
            c = cells[(cells["arm"] == arm) & (cells["N"] == n)].sort_values("mu")
            _line(ax, c["mu"], c["delta"], arm)
        ax.set_title(f"N = {n}, K = 30", fontsize=11)
        ax.set_xlabel(r"$\mu$")
        ax.set_ylim(-0.03, 1.05)
        _style_axes(ax)
    np.atleast_1d(axes)[0].set_ylabel(r"Normalized profit $\Delta$")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    labels = ["reset to the top grid point" if "p^M" not in lab else "reset to $p^M$" for lab in labels]
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp12_delta_by_mu.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("exp12 runs per arm:", runs.groupby("arm").size().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Line figures and tables for exp10-exp12.")
    parser.add_argument("--k", type=int, default=30, help="K slice for the line figures.")
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    exp10(args.k)
    exp11(args.k)
    exp12()
    print(f"Figures: {FIG_DIR}\nTables:  {TAB_DIR}")
