"""
Publication heatmaps (K x mu, one figure per N and per arm): Delta, average
lowest price, rule shares, price instability.

2026-12-01: reads any results folder through the cached per-run summary
(analysis/run_summary.py) instead of re-reading every parquet file, and
recognizes the seller-level reset arms of exp10-exp12.

    python analysis/viz_heatmap_k_mu_by_n_pub.py                       # exp10 (default)
    python analysis/viz_heatmap_k_mu_by_n_pub.py --results-dir-name results        # submitted-paper data
    python analysis/viz_heatmap_k_mu_by_n_pub.py --rounds 30 --min-runs 30         # complete cells only

Figures go to analysis/figures/heatmaps_k_mu_by_n_pub            (results)
              analysis/figures/heatmaps_k_mu_by_n_pub_<exp>       (results_<exp>)
File names: heatmap_<metric>_<arm>_N<N>.png, arm = 3strats / 4strats / rnone / rall / ...
"""
import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time
from datetime import datetime

# Project Root
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))
sys.path.append(str(Path(__file__).resolve().parent))

from src.strategies import ID_TO_NAME, ACT_UNDERCUT, ACT_MATCH, ACT_ABOVE, ACT_UNDER_RESET
from run_summary import load_run_summary, cell_summary, arm_label

# --- Global color map ---
ACTION_COLOR_MAP = {
    ACT_UNDERCUT: "#e74c3c",  # Red
    ACT_MATCH: "#3498db",     # Blue
    ACT_ABOVE: "#2ecc71",     # Green
    ACT_UNDER_RESET: "#9b59b6"  # Purple
}


def figure_dir_for(results_dir_name: str, base: str = "heatmaps_k_mu_by_n_pub") -> Path:
    suffix = "" if results_dir_name == "results" else "_" + results_dir_name.replace("results_", "")
    return project_root / "analysis" / "figures" / f"{base}{suffix}"


def load_all_heatmap_data(results_dir_name="results_exp10", rounds=None, min_runs=1):
    """One row per (arm, N, mu, K): avg_delta, avg_price, price_std, share_<rule id>, n_runs."""
    runs = load_run_summary(results_dir_name)
    if runs.empty:
        return pd.DataFrame()
    if rounds is not None:
        runs = runs[runs["run_id"] < rounds]
    cells = cell_summary(runs)
    incomplete = cells[cells["n_runs"] < min_runs]
    if len(incomplete):
        print(f"Dropping {len(incomplete)} cells with fewer than {min_runs} runs.")
    cells = cells[cells["n_runs"] >= min_runs].copy()
    print("Runs per cell:", cells.groupby("arm")["n_runs"].agg(["min", "max", "count"]).to_dict("index"))
    return cells


def draw_fixed_order_action_heatmap(ax, df_n, mu_values, k_values, valid_actions):
    """
    Draw split tiles with fixed action order left-to-right.
    """
    ax.set_xlim(0, len(mu_values))
    ax.set_ylim(0, len(k_values))

    ax.set_xticks(np.arange(len(mu_values)) + 0.5)
    ax.set_xticklabels(mu_values)
    ax.set_yticks(np.arange(len(k_values)) + 0.5)
    ax.set_yticklabels(k_values)
    ax.set_xlabel("$\\mu$")
    ax.set_ylabel("K")
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9)

    sorted_k = sorted(k_values, reverse=True)

    for row_idx, k_val in enumerate(sorted_k):
        for col_idx, mu_val in enumerate(mu_values):
            mask = (df_n["K"] == k_val) & (df_n["mu"] == mu_val)
            if not mask.any():
                continue

            row_data = df_n[mask].iloc[0]

            y_pos = len(k_values) - 1 - row_idx
            x_pos = col_idx

            # Fixed order: undercut, match, above, undercut+reset
            cursor = 0.0
            for aid in valid_actions:
                share = row_data.get(f"share_{aid}", 0.0)
                if share <= 0:
                    continue
                color = ACTION_COLOR_MAP.get(aid, "gray")
                rect = mpatches.Rectangle(
                    (x_pos + cursor, y_pos), width=share, height=1,
                    facecolor=color, edgecolor="none"
                )
                ax.add_patch(rect)
                cursor += share

            border = mpatches.Rectangle(
                (x_pos, y_pos), 1, 1,
                fill=False, edgecolor="white", linewidth=1
            )
            ax.add_patch(border)

    for spine in ax.spines.values():
        spine.set_visible(False)

    patches = []
    for aid in valid_actions:
        color = ACTION_COLOR_MAP.get(aid, "black")
        label = f"{ID_TO_NAME.get(aid, str(aid))}"
        patches.append(mpatches.Patch(color=color, label=label))

    ax.legend(
        handles=patches,
        bbox_to_anchor=(0.5, -0.24),
        loc="upper center",
        ncol=len(valid_actions),
        borderaxespad=0.0,
        fontsize=10,
        title="Rule Type",
        title_fontsize=10,
        frameon=False,
    )


def plot_heatmaps(df_summary, results_dir_name="results_exp10"):
    sns.set_context("talk")
    plt.rcParams.update({"font.size": 12})
    df_summary = df_summary[~np.isclose(df_summary["mu"], 0.01)].copy()

    unique_Ns = sorted(df_summary["N"].unique())
    unique_arms = sorted(df_summary["arm"].unique())

    fig_dir = figure_dir_for(results_dir_name)
    fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving figures to {fig_dir} ...")

    count = 0
    for arm in unique_arms:
        df_strat = df_summary[df_summary["arm"] == arm]

        # Seller-level reset arms (rnone, rall, r100, ...) all have the three plain
        # rules; only the legacy 4-rule arm has Undercut+Reset as a separate rule.
        valid_actions = [ACT_UNDERCUT, ACT_MATCH, ACT_ABOVE]
        if "4strats" in arm:
            valid_actions.append(ACT_UNDER_RESET)
        rules_label = {"3strats": "3 Rules Set", "4strats": "4 Rules Set"}.get(arm, arm_label(arm))
        safe_label = arm

        for n in unique_Ns:
            df_n = df_strat[df_strat["N"] == n]
            if df_n.empty:
                continue

            try:
                pivot_delta = df_n.pivot(index="K", columns="mu", values="avg_delta").sort_index(ascending=False)
                pivot_price = df_n.pivot(index="K", columns="mu", values="avg_price").sort_index(ascending=False)
                pivot_std = df_n.pivot(index="K", columns="mu", values="price_std").sort_index(ascending=False)

                mu_values = sorted(df_n["mu"].unique())
                k_values = sorted(df_n["K"].unique())

                # 1) Collusion Index
                fig, ax = plt.subplots(1, 1, figsize=(8, 6))
                sns.heatmap(pivot_delta, annot=True, fmt=".2f", cmap="RdYlBu_r", ax=ax, vmin=0, vmax=1)
                ax.set_title(f"Normalized Profit Index: $\\Delta$ (N={n}, {rules_label})")
                ax.set_xlabel("$\\mu$")
                ax.set_ylabel("K")
                save_path = fig_dir / f"heatmap_delta_{safe_label}_N{n}.png"
                plt.tight_layout()
                plt.savefig(save_path, dpi=150)
                plt.close(fig)
                count += 1

                # 2) Avg Price
                fig, ax = plt.subplots(1, 1, figsize=(8, 6))
                sns.heatmap(pivot_price, annot=True, fmt=".2f", cmap="viridis", ax=ax)
                ax.set_title(f"Average Lowest Price (N={n}, {rules_label})")
                ax.set_xlabel("$\\mu$")
                ax.set_ylabel("K")
                save_path = fig_dir / f"heatmap_avg_price_{safe_label}_N{n}.png"
                plt.tight_layout()
                plt.savefig(save_path, dpi=150)
                plt.close(fig)
                count += 1

                # 3) Action Share
                fig, ax = plt.subplots(1, 1, figsize=(10, 7))
                ax.set_position([0.125, 0.14, 0.62, 0.74])
                ax.set_title(f"Algorithmic Rule Share (N={n}, {rules_label})")
                draw_fixed_order_action_heatmap(ax, df_n, mu_values, k_values, valid_actions)
                legend = ax.get_legend()
                if legend is not None:
                    handles = legend.legend_handles
                    labels = [t.get_text() for t in legend.get_texts()]
                    legend.remove()
                    ax.legend(
                        handles=handles,
                        labels=labels,
                        bbox_to_anchor=(1.01, 1.0),
                        loc="upper left",
                        ncol=1,
                        borderaxespad=0.0,
                        fontsize=10,
                        title="Rule Type",
                        title_fontsize=10,
                        frameon=False,
                    )
                save_path = fig_dir / f"heatmap_action_share_{safe_label}_N{n}.png"
                plt.savefig(save_path, dpi=150)
                plt.close(fig)
                count += 1

                # 4) Price Instability
                fig, ax = plt.subplots(1, 1, figsize=(8, 6))
                sns.heatmap(pivot_std, annot=True, fmt=".2f", cmap="magma", ax=ax)
                ax.set_title(f"Price Instability (Std Dev) (N={n}, {rules_label})")
                ax.set_xlabel("$\\mu$")
                ax.set_ylabel("K")
                save_path = fig_dir / f"heatmap_price_std_{safe_label}_N{n}.png"
                plt.tight_layout()
                plt.savefig(save_path, dpi=150)
                plt.close(fig)
                count += 1

            except Exception as e:
                print(f"Error plotting N={n}: {e}")
                import traceback

                traceback.print_exc()

    print(f"Done! Generated {count} heatmaps (split into separate figures).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="K x mu heatmaps per N and arm.")
    parser.add_argument("--results-dir-name", default="results_exp10",
                        help="Folder under data/ (results_exp10, results_exp11, results, ...).")
    parser.add_argument("--rounds", type=int, default=None, help="Use only run ids below this number.")
    parser.add_argument("--min-runs", type=int, default=1, help="Drop cells with fewer runs than this.")
    args = parser.parse_args()

    start_time = time.time()
    print("Loading heatmap data...")
    print(f"Start time: {datetime.now().isoformat(timespec='seconds')}")
    df = load_all_heatmap_data(args.results_dir_name, rounds=args.rounds, min_runs=args.min_runs)
    if not df.empty:
        plot_heatmaps(df, args.results_dir_name)
        print("All heatmaps generated.")
    else:
        print("No data found.")

    elapsed = time.time() - start_time
    print(f"Total elapsed time: {elapsed/60:.2f} minutes.")
