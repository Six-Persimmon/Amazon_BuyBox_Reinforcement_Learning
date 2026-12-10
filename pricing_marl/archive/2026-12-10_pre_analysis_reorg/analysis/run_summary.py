"""
run_summary.py  (added 2026-12-01)

One row per run for any results folder under data/, with a cache so that the
figure and table scripts do not re-read tens of thousands of parquet files.

Used by
    analysis/viz_heatmap_k_mu_by_n_pub.py
    analysis/viz_heatmap_strat_delta_diff.py
    analysis/viz_reset_exp11_exp12.py

Command line (builds / refreshes the cache and prints a short overview):
    python analysis/run_summary.py --results-dir-name results_exp10
    python analysis/run_summary.py --results-dir-name results_exp10 --rebuild

The cache is incremental: runs already summarized are skipped, so it is cheap
to call again after downloading more data. Cache file:
    data/analysis_cache/run_summary_<results_dir_name>.parquet

Columns
    results_dir, experiment, arm, N, mu, K, run_id
    delta            mean normalized profit over the evaluation window
    price_min_mean, price_min_std, price_mean_mean
    floor_share      share of evaluation periods with the lowest price at the grid floor
    episode          outer episode at which training stopped
    converged        True if the convergence rule fired before max_episodes
    eps_stop         exploration rate exp(-beta * episode) when training stopped
    cnt_0..cnt_4     seller-periods spent on each rule id (0 U, 1 M, 2 A, 3 U+R, 4 M+R)
    n_seller_steps   total seller-periods (= rows * N)
    nU_last, nM_last, nA_last   number of sellers on each rule in the last block
    n_reset          number of reset-enabled sellers (seller-level reset)
    reset_target     "ceiling" / "monopoly"
    delta_reset, delta_plain    normalized profit by seller type (NaN if type absent)
    price_reset, price_plain    average own price by seller type
    shareU_reset, shareM_reset, shareA_reset, shareU_plain, shareM_plain, shareA_plain
    mtime            modification time of the run file (cluster write time; rsync -a keeps it)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.environment import compute_nash_and_monopoly_static, get_demand_and_profit_static

EXP_DIR_RE = re.compile(r"^scan_(?P<label>.+?)_mu(?P<mu>[-0-9.]+)_k(?P<K>[-0-9.]+)$")
RUN_FILE_RE = re.compile(r"^run_(?P<run_id>\d+)\.parquet$")
KEY_COLS = ["experiment", "N", "run_id"]
MAX_ACTION_ID = 4

# arm tag -> (label used in titles and tables, short text for legends)
ARM_LABELS = {
    "3strats": "3 Rules",
    "4strats": "4 Rules",
    "rnone": "3 Rules",
    "rall": "3 Rules with Reset",
    "rallpm": "3 Rules with Reset to $p^M$",
    "r000": "0 of 3 sellers with Reset",
    "r100": "1 of 3 sellers with Reset",
    "r110": "2 of 3 sellers with Reset",
    "r111": "3 of 3 sellers with Reset",
}


def arm_from_label(label: str) -> str:
    """'rall_3strats' -> 'rall'; '3strats' / '4strats' / 'wexp_4strats' unchanged."""
    m = re.match(r"^(?P<arm>.+)_3strats$", label)
    return m.group("arm") if m else label


def arm_label(arm: str) -> str:
    return ARM_LABELS.get(arm, arm)


def cache_path(results_dir_name: str) -> Path:
    return project_root / "data" / "analysis_cache" / f"run_summary_{results_dir_name}.parquet"


def _reset_flags(cfg: dict) -> list[int]:
    n = int(cfg["num_sellers"])
    spec = cfg.get("reset_by_seller")
    if spec is None or spec == "none":
        return [0] * n
    if spec == "all":
        return [1] * n
    return [int(x) for x in spec]


def _summarize_one(run_path: str, cfg: dict, meta: dict) -> dict:
    df = pd.read_parquet(run_path)
    n = int(cfg["num_sellers"])
    flags = np.array(_reset_flags(cfg), dtype=bool)

    p_nash, p_mon = compute_nash_and_monopoly_static(n, cfg["a_val"], cfg["mu"], cfg["a0"], cfg["c_val"])
    pi_nash = float(get_demand_and_profit_static([p_nash] * n, cfg["a_val"], cfg["mu"], cfg["a0"], cfg["c_val"])[0])
    pi_mon = float(get_demand_and_profit_static([p_mon] * n, cfg["a_val"], cfg["mu"], cfg["a0"], cfg["c_val"])[0])
    denom = pi_mon - pi_nash if (pi_mon - pi_nash) > 1e-9 else 1.0
    step = (p_mon - p_nash) / (cfg["num_grids"] - 3)
    floor_price = max(p_nash - step, cfg["c_val"])

    acts = df[[f"a_{i}" for i in range(n)]].to_numpy()
    prices = df[[f"p_{i}" for i in range(n)]].to_numpy(dtype=float)
    profits = df[[f"pi_{i}" for i in range(n)]].to_numpy(dtype=float)
    price_min = df["price_min"].to_numpy(dtype=float)
    episode = int(df["episode"].iloc[0])

    rec = dict(meta)
    rec.update(
        delta=float(df["delta"].mean()),
        price_min_mean=float(price_min.mean()),
        price_min_std=float(price_min.std()),
        price_mean_mean=float(df["price_mean"].mean()),
        floor_share=float(np.mean(np.abs(price_min - floor_price) < 1e-4)),
        episode=episode,
        converged=bool(df["converged"].iloc[0]),
        eps_stop=float(np.exp(-cfg["beta"] * episode)),
        n_seller_steps=int(acts.size),
        n_reset=int(flags.sum()),
        reset_target=str(cfg.get("reset_target", "ceiling")),
        mtime=float(os.path.getmtime(run_path)),
    )
    for aid in range(MAX_ACTION_ID + 1):
        rec[f"cnt_{aid}"] = int((acts == aid).sum())
    last = acts[-1]
    rec["nU_last"], rec["nM_last"], rec["nA_last"] = (int((last == a).sum()) for a in (0, 1, 2))

    for name, mask in (("reset", flags), ("plain", ~flags)):
        if mask.any():
            rec[f"delta_{name}"] = float((profits[:, mask].mean() - pi_nash) / denom)
            rec[f"price_{name}"] = float(prices[:, mask].mean())
            sub = acts[:, mask]
            for letter, a in (("U", 0), ("M", 1), ("A", 2)):
                rec[f"share{letter}_{name}"] = float((sub == a).mean())
        else:
            rec[f"delta_{name}"] = np.nan
            rec[f"price_{name}"] = np.nan
            for letter in "UMA":
                rec[f"share{letter}_{name}"] = np.nan
    return rec


def _discover(results_root: Path) -> list[tuple[str, dict, dict]]:
    tasks = []
    for exp_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        m = EXP_DIR_RE.match(exp_dir.name)
        if not m:
            continue
        label = m.group("label")
        for n_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir() and p.name.startswith("N_")):
            cfg_path = exp_dir / f"Config_{n_dir.name}.json"
            if not cfg_path.exists():
                inner = list(n_dir.glob("Config_*.json"))
                if not inner:
                    continue
                cfg_path = inner[0]
            cfg = json.loads(cfg_path.read_text())
            for pf in n_dir.glob("run_*.parquet"):
                rm = RUN_FILE_RE.match(pf.name)
                if not rm:
                    continue
                meta = {
                    "results_dir": results_root.name,
                    "experiment": exp_dir.name,
                    "arm": arm_from_label(label),
                    "N": int(cfg["num_sellers"]),
                    "mu": float(cfg["mu"]),
                    "K": int(cfg["K"]),
                    "run_id": int(rm.group("run_id")),
                }
                tasks.append((str(pf), cfg, meta))
    return tasks


def load_run_summary(results_dir_name: str, rebuild: bool = False, n_jobs: int | None = None,
                     verbose: bool = True) -> pd.DataFrame:
    """Per-run summary for data/<results_dir_name>, read from / added to the cache."""
    from joblib import Parallel, delayed

    results_root = project_root / "data" / results_dir_name
    if not results_root.exists():
        raise FileNotFoundError(results_root)
    cpath = cache_path(results_dir_name)

    cached = None
    if cpath.exists() and not rebuild:
        cached = pd.read_parquet(cpath)

    tasks = _discover(results_root)
    if cached is not None and not cached.empty:
        done = set(map(tuple, cached[KEY_COLS].itertuples(index=False, name=None)))
        tasks = [t for t in tasks if (t[2]["experiment"], t[2]["N"], t[2]["run_id"]) not in done]

    if tasks:
        if verbose:
            print(f"[run_summary] {results_dir_name}: summarizing {len(tasks)} new runs ...")
        n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
        rows = Parallel(n_jobs=n_jobs, batch_size=64)(
            delayed(_summarize_one)(p, cfg, meta) for p, cfg, meta in tasks
        )
        new = pd.DataFrame(rows)
        out = new if cached is None or cached.empty else pd.concat([cached, new], ignore_index=True)
        out = out.sort_values(["arm", "N", "mu", "K", "run_id"]).reset_index(drop=True)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cpath, index=False)
    else:
        out = cached if cached is not None else pd.DataFrame()

    if verbose:
        print(f"[run_summary] {results_dir_name}: {len(out)} runs (cache: {cpath})")
    return out


def add_action_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Per-run share of seller-periods on each rule id (share_0 .. share_4)."""
    df = df.copy()
    for aid in range(MAX_ACTION_ID + 1):
        df[f"share_{aid}"] = df[f"cnt_{aid}"] / df["n_seller_steps"]
    return df


def cell_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse runs to one row per (arm, N, mu, K)."""
    df = add_action_shares(df)
    agg = {
        "n_runs": ("run_id", "count"),
        "avg_delta": ("delta", "mean"),
        "sd_delta": ("delta", "std"),
        "avg_price": ("price_min_mean", "mean"),
        "price_std": ("price_min_std", "mean"),
        "floor_share": ("floor_share", "mean"),
        "episode": ("episode", "mean"),
        "converged": ("converged", "mean"),
    }
    for aid in range(MAX_ACTION_ID + 1):
        agg[f"share_{aid}"] = (f"share_{aid}", "mean")
    return df.groupby(["arm", "N", "mu", "K"], as_index=False).agg(**agg)


def paired_runs(df: pd.DataFrame, arm_a: str, arm_b: str) -> pd.DataFrame:
    """Keep only (N, mu, K, run_id) present in both arms (same seeds in both)."""
    key = ["N", "mu", "K", "run_id"]
    a = df[df["arm"] == arm_a]
    b = df[df["arm"] == arm_b]
    common = a[key].merge(b[key], on=key)
    return pd.concat([a.merge(common, on=key), b.merge(common, on=key)], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build / refresh the per-run summary cache.")
    parser.add_argument("--results-dir-name", default="results_exp10")
    parser.add_argument("--rebuild", action="store_true", help="Ignore the existing cache.")
    parser.add_argument("--jobs", type=int, default=None)
    args = parser.parse_args()

    df = load_run_summary(args.results_dir_name, rebuild=args.rebuild, n_jobs=args.jobs)
    if df.empty:
        print("No runs found.")
        return
    overview = (
        df.groupby(["arm", "N"])
        .agg(runs=("run_id", "count"), cells=("experiment", "nunique"), delta=("delta", "mean"),
             episode=("episode", "mean"), converged=("converged", "mean"))
        .round(3)
    )
    print(overview.to_string())


if __name__ == "__main__":
    main()
