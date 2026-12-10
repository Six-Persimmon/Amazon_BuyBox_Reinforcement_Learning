"""
Difference heatmaps (K x mu, one figure per N): Delta(arm B) - Delta(arm A).

2026-12-01: reads any results folder through the cached per-run summary
(analysis/run_summary.py); default comparison is the seller-level reset
contrast of exp10, "3 rules with reset" (rall) minus "3 rules" (rnone), on
paired seeds (only run ids present in both arms of a cell are used).

    python analysis/viz_heatmap_strat_delta_diff.py                                   # exp10: rall - rnone
    python analysis/viz_heatmap_strat_delta_diff.py --results-dir-name results        # paper: 4strats - 3strats
    python analysis/viz_heatmap_strat_delta_diff.py --min-pairs 30                    # complete cells only

Figures: analysis/figures/heatmaps_strat_diff          (results)
         analysis/figures/heatmaps_strat_diff_<exp>    (results_<exp>)
Table:   analysis/tables/delta_diff_<results_dir_name>.csv
"""
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import time

# Project Root
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))
sys.path.append(str(Path(__file__).resolve().parent))

from run_summary import load_run_summary, paired_runs, arm_label

# default (baseline arm A, treatment arm B) per results folder
DEFAULT_ARMS = {
    "results": ("3strats", "4strats"),
    "result_K30_qtable": ("3strats", "4strats"),
    "results_exp10": ("rnone", "rall"),
}


def figure_dir_for(results_dir_name: str) -> Path:
    suffix = "" if results_dir_name == "results" else "_" + results_dir_name.replace("results_", "")
    return project_root / "analysis" / "figures" / f"heatmaps_strat_diff{suffix}"


def load_diff_data(results_dir_name, arm_a, arm_b, rounds=None, min_pairs=1):
    """One row per (N, mu, K): mean Delta in each arm on paired seeds, their difference, and a paired SE."""
    runs = load_run_summary(results_dir_name)
    if runs.empty:
        return pd.DataFrame()
    if rounds is not None:
        runs = runs[runs["run_id"] < rounds]
    paired = paired_runs(runs, arm_a, arm_b)
    if paired.empty:
        return pd.DataFrame()
    wide = paired.pivot_table(index=["N", "mu", "K", "run_id"], columns="arm", values="delta").reset_index()
    wide["diff"] = wide[arm_b] - wide[arm_a]
    cells = wide.groupby(["N", "mu", "K"], as_index=False).agg(
        n_pairs=("diff", "count"),
        delta_a=(arm_a, "mean"),
        delta_b=(arm_b, "mean"),
        diff=("diff", "mean"),
        diff_sd=("diff", "std"),
    )
    cells["diff_se"] = cells["diff_sd"] / np.sqrt(cells["n_pairs"])
    dropped = int((cells["n_pairs"] < min_pairs).sum())
    if dropped:
        print(f"Dropping {dropped} cells with fewer than {min_pairs} paired runs.")
    cells = cells[cells["n_pairs"] >= min_pairs].copy()
    print(f"Paired runs per cell: min {cells['n_pairs'].min()}, max {cells['n_pairs'].max()}, cells {len(cells)}")
    return cells


def plot_diff_heatmaps(cells, results_dir_name, arm_a, arm_b):
    sns.set_context("talk")
    plt.rcParams.update({'font.size': 12})
    cells = cells[~np.isclose(cells['mu'], 0.01)].copy()
    label_a, label_b = arm_label(arm_a), arm_label(arm_b)

    fig_dir = figure_dir_for(results_dir_name)
    fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving figures to {fig_dir} ...")

    # one common color scale across N so the figures can be compared
    limit = max(0.1, float(cells["diff"].abs().max()))

    count = 0
    for n in sorted(cells['N'].unique()):
        df_n = cells[cells['N'] == n]
        if df_n.empty:
            continue
        try:
            pivot_diff = df_n.pivot(index="K", columns="mu", values="diff").sort_index(ascending=False)

            plt.figure(figsize=(12, 10))
            plt.title(
                f"$\\Delta$ difference: {label_b} $-$ {label_a} | N={n}\n"
                f"Values < 0: adding reset lowers profits. Values > 0: reset raises profits."
                if arm_b.startswith("rall") else
                f"Delta Difference ({arm_b} - {arm_a}) | N={n}\n"
                f"Values > 0: {arm_b} is more collusive. Values < 0: {arm_a} is more collusive.",
                fontsize=16, pad=20
            )
            sns.heatmap(
                pivot_diff,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                center=0,
                vmin=-limit,
                vmax=limit,
                square=True,
                linewidths=.5,
                cbar_kws={'label': f'Delta ({arm_b}) - Delta ({arm_a})'}
            )
            plt.xlabel("$\\mu$")
            plt.ylabel("K")
            plt.tight_layout()

            save_path = fig_dir / f"heatmap_delta_diff_N{n}.png"
            plt.savefig(save_path, dpi=150)
            plt.close()
            count += 1
            print(f"Generated diff heatmap for N={n}")

        except Exception as e:
            print(f"Error plotting N={n}: {e}")
            import traceback
            traceback.print_exc()

    print(f"Done! Generated {count} difference heatmaps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Delta difference heatmaps between two arms.")
    parser.add_argument("--results-dir-name", default="results_exp10")
    parser.add_argument("--arm-a", default=None, help="Baseline arm (default depends on the folder).")
    parser.add_argument("--arm-b", default=None, help="Treatment arm; the figure shows B - A.")
    parser.add_argument("--rounds", type=int, default=None, help="Use only run ids below this number.")
    parser.add_argument("--min-pairs", type=int, default=1, help="Drop cells with fewer paired runs.")
    args = parser.parse_args()

    default_a, default_b = DEFAULT_ARMS.get(args.results_dir_name, ("3strats", "4strats"))
    arm_a = args.arm_a or default_a
    arm_b = args.arm_b or default_b

    start_time = time.time()
    print(f"Loading data for Diff Analysis: {arm_b} - {arm_a} in {args.results_dir_name} ...")
    cells = load_diff_data(args.results_dir_name, arm_a, arm_b, rounds=args.rounds, min_pairs=args.min_pairs)
    if not cells.empty:
        table_path = project_root / "analysis" / "tables" / f"delta_diff_{args.results_dir_name}.csv"
        table_path.parent.mkdir(parents=True, exist_ok=True)
        cells.rename(columns={"delta_a": f"delta_{arm_a}", "delta_b": f"delta_{arm_b}"}).round(4).to_csv(table_path, index=False)
        print(f"Wrote {table_path}")
        plot_diff_heatmaps(cells, args.results_dir_name, arm_a, arm_b)
        print("All difference heatmaps generated.")
    else:
        print("No paired data found.")

    elapsed = time.time() - start_time
    print(f"Total elapsed time: {elapsed/60:.2f} minutes.")
