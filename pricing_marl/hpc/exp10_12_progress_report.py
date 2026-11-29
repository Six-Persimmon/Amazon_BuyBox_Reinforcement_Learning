#!/usr/bin/env python3
"""
Progress report for the seller-level reset experiments (exp10, exp11, exp12).

Usage (from the project root):
  python hpc/exp10_12_progress_report.py --exp 10
  python hpc/exp10_12_progress_report.py --exp 11 --set r110
  python hpc/exp10_12_progress_report.py --exp 10 --root /path/to/data/results_exp10 --rounds 100

The expected grid (N / mu / K / set tags / rounds) is read from the experiment
script itself, so it stays in sync. A run counts as done only when both
run_<id>.parquet and run_<id>_qtable.parquet exist ("paired").
"""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

SCRIPTS = {
    "10": "exp10_seller_reset_main.py",
    "11": "exp11_reset_mixed_n3.py",
    "12": "exp12_reset_target_pm.py",
}
RUN_RE = re.compile(r"^run_(\d+)\.parquet$")
QTABLE_RE = re.compile(r"^run_(\d+)_qtable\.parquet$")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _grid_from_script(script: Path) -> dict:
    wanted = {"N_VALUES", "MU_VALUES", "K_VALUES", "SET_TAGS", "ROUNDS_PER_CONFIG"}
    found = {}
    for node in ast.parse(script.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    found[target.id] = ast.literal_eval(node.value)
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(f"Could not read {sorted(missing)} from {script}")
    return found


def _default_root(exp: str) -> Path:
    bigdata = Path(f"~/bigdata/pricing_marl/data/results_exp{exp}").expanduser()
    if bigdata.exists():
        return bigdata
    return PROJECT_ROOT / "data" / f"results_exp{exp}"


def _paired_ids(n_dir: Path) -> tuple[set, set]:
    evals, qtables = set(), set()
    if n_dir.exists():
        for p in n_dir.glob("run_*.parquet"):
            m = RUN_RE.match(p.name)
            if m:
                evals.add(int(m.group(1)))
                continue
            m = QTABLE_RE.match(p.name)
            if m:
                qtables.add(int(m.group(1)))
    return evals, qtables


def main() -> None:
    parser = argparse.ArgumentParser(description="Progress report for exp10 / exp11 / exp12.")
    parser.add_argument("--exp", required=True, choices=sorted(SCRIPTS), help="Experiment number")
    parser.add_argument("--root", default=None, help="Results root (default: data/results_exp<NN>)")
    parser.add_argument("--rounds", type=int, default=None, help="Runs per cell (default: from the script)")
    parser.add_argument("--set", dest="only_set", default=None, help="Report one set tag only")
    parser.add_argument("--n-values", default=None, help="Comma-separated N subset")
    parser.add_argument("--recent", type=int, default=5, help="Show the N most recently written files")
    args = parser.parse_args()

    grid = _grid_from_script(PROJECT_ROOT / "experiments" / SCRIPTS[args.exp])
    root = Path(args.root).expanduser() if args.root else _default_root(args.exp)
    rounds = args.rounds or grid["ROUNDS_PER_CONFIG"]
    tags = [args.only_set] if args.only_set else grid["SET_TAGS"]
    n_values = [int(x) for x in args.n_values.split(",")] if args.n_values else grid["N_VALUES"]

    print(f"exp{args.exp}  results root: {root}")
    print(f"N: {n_values} | mu: {len(grid['MU_VALUES'])} values | K: {grid['K_VALUES']} | rounds: {rounds}")
    print("-" * 64)
    if not root.exists():
        print("[no results yet] results root does not exist")
        return

    total_done = total_expected = 0
    for tag in tags:
        tag_done = tag_expected = 0
        per_n = {}
        incomplete = []
        unpaired = 0
        for n in n_values:
            n_done = 0
            for mu in grid["MU_VALUES"]:
                for k in grid["K_VALUES"]:
                    n_dir = root / f"scan_{tag}_3strats_mu{mu}_k{k}" / f"N_{n}"
                    evals, qtables = _paired_ids(n_dir)
                    paired = len((evals & qtables) & set(range(rounds)))
                    unpaired += len(evals ^ qtables)
                    n_done += paired
                    if paired < rounds:
                        incomplete.append((n_dir, paired))
            n_expected = len(grid["MU_VALUES"]) * len(grid["K_VALUES"]) * rounds
            per_n[n] = (n_done, n_expected)
            tag_done += n_done
            tag_expected += n_expected
        print(f"[{tag}]  {tag_done}/{tag_expected} paired runs  ({100.0 * tag_done / tag_expected:.1f}%)")
        for n, (done, expected) in per_n.items():
            print(f"    N={n:<3d} {done}/{expected}  ({100.0 * done / expected:.1f}%)")
        if unpaired:
            print(f"    runs with only one of the two files (in progress or interrupted): {unpaired}")
        if incomplete and tag_done > 0:
            print(f"    incomplete cells: {len(incomplete)}; first few:")
            for n_dir, paired in incomplete[:5]:
                print(f"      {n_dir.relative_to(root)}  {paired}/{rounds}")
        total_done += tag_done
        total_expected += tag_expected

    print("-" * 64)
    print(f"[ALL]  {total_done}/{total_expected} paired runs  ({100.0 * total_done / total_expected:.1f}%)")

    if args.recent > 0:
        files = sorted(root.rglob("run_*.parquet"), key=lambda p: p.stat().st_mtime)[-args.recent:]
        if files:
            print(f"Most recent {len(files)} files:")
            for p in files:
                print(f"  {p.relative_to(root)}")


if __name__ == "__main__":
    main()
