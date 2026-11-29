"""
Shared driver for the seller-level reset experiments (exp10, exp11, exp12).

Each experiment file only declares its grid and its reset configurations and
then calls run_reset_experiment(). Conventions are the same as exp05-exp09:

  - env-var overrides named PRICING_MARL_EXP<NN>_*:
        FILTER_N, FILTER_MU, FILTER_K       comma-separated subsets of the grid
        EXPERIMENT_SET                      comma-separated subset of the set tags
        ROUNDS_PER_CONFIG, MAX_EPISODES, CONVERGE_PERIOD, EVAL_H, BETA
        RESULTS_DIR, N_JOBS
  - batch folders  scan_<tag>_3strats_mu<mu>_k<K>/N_<N>/
  - output root    data/results_exp<NN>
  - finished run ids are skipped, so a killed job can simply be resubmitted.

All sellers always choose among the same three rules (Undercut, Match, Above).
What varies is which sellers are reset-enabled (Config.reset_by_seller) and
where a reset jumps to (Config.reset_target).
"""

import itertools
import os
import sys
import time
from datetime import datetime
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.runner import run_experiment_batch
from src.strategies import ACT_ABOVE, ACT_MATCH, ACT_UNDERCUT

RULES_3 = [ACT_UNDERCUT, ACT_MATCH, ACT_ABOVE]


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}"


def _parse_csv_env(env_name: str, cast_fn):
    raw = os.getenv(env_name)
    if not raw:
        return None
    values = [cast_fn(token.strip()) for token in raw.split(",") if token.strip()]
    if not values:
        raise ValueError(f"{env_name} is set but empty.")
    return values


def _filter_values(full_values, requested_values, label: str, float_mode: bool = False):
    if requested_values is None:
        return list(full_values)
    if float_mode:
        matched = [v for v in full_values if any(abs(v - req) <= 1e-12 for req in requested_values)]
        missing = [req for req in requested_values if not any(abs(v - req) <= 1e-12 for v in full_values)]
    else:
        matched = [v for v in full_values if v in set(requested_values)]
        missing = [req for req in requested_values if req not in full_values]
    if missing:
        raise ValueError(f"{label} filter contains unsupported values: {missing}")
    if not matched:
        raise ValueError(f"{label} filter removed all values.")
    return matched


def run_reset_experiment(
    exp_id: str,
    n_values,
    mu_values,
    k_values,
    experiment_sets: dict,
    rounds_per_config: int,
    max_episodes: int,
    converge_period: int,
    eval_h: int,
):
    """
    experiment_sets maps a folder tag to Config overrides, e.g.
        {"rall": {"reset_by_seller": "all"}, "rnone": {"reset_by_seller": None}}
    """
    prefix = f"PRICING_MARL_{exp_id.upper()}"

    n_values = _filter_values(n_values, _parse_csv_env(f"{prefix}_FILTER_N", int), "N")
    mu_values = _filter_values(mu_values, _parse_csv_env(f"{prefix}_FILTER_MU", float), "Mu", float_mode=True)
    k_values = _filter_values(k_values, _parse_csv_env(f"{prefix}_FILTER_K", int), "K")

    only_sets = _parse_csv_env(f"{prefix}_EXPERIMENT_SET", str)
    if only_sets:
        unknown = [s for s in only_sets if s not in experiment_sets]
        if unknown:
            raise ValueError(f"Unknown {prefix}_EXPERIMENT_SET {unknown}. Valid: {list(experiment_sets)}")
        experiment_sets = {tag: experiment_sets[tag] for tag in experiment_sets if tag in only_sets}

    rounds_per_config = int(os.getenv(f"{prefix}_ROUNDS_PER_CONFIG", rounds_per_config))
    max_episodes = int(os.getenv(f"{prefix}_MAX_EPISODES", max_episodes))
    converge_period = int(os.getenv(f"{prefix}_CONVERGE_PERIOD", converge_period))
    eval_h = int(os.getenv(f"{prefix}_EVAL_H", eval_h))
    beta = float(os.getenv(f"{prefix}_BETA", "1e-5"))

    env_n_jobs = os.getenv(f"{prefix}_N_JOBS") or os.getenv("PRICING_MARL_N_JOBS")
    slurm_cpus = os.getenv("SLURM_CPUS_PER_TASK")
    if env_n_jobs is not None:
        n_jobs = int(env_n_jobs)
    elif slurm_cpus is not None:
        n_jobs = int(slurm_cpus)
    else:
        n_jobs = None

    results_dir = os.getenv(f"{prefix}_RESULTS_DIR") or (project_root / "data" / f"results_{exp_id.lower()}")

    print(f"Starting {exp_id} (seller-level reset)...")
    print(f"N: {n_values}")
    print(f"Mu: {mu_values}")
    print(f"K: {k_values}")
    print(f"Sets: { {tag: cfg for tag, cfg in experiment_sets.items()} }")
    print(f"Rounds per config: {rounds_per_config}")
    print(f"Max episodes: {max_episodes}")
    print(f"Converge period: {converge_period}")
    print(f"Eval horizon: {eval_h}")
    print(f"Beta: {beta}")
    print(f"Results dir: {results_dir}")
    print("-" * 50)

    overall_start = time.perf_counter()
    combinations = list(itertools.product(mu_values, k_values))
    total_batches = len(experiment_sets) * len(combinations)
    batch_counter = 0

    for tag, overrides in experiment_sets.items():
        print(f"\n[[[ STARTING {exp_id} SET: {tag}  {overrides} ]]]")
        for mu_val, k_val in combinations:
            batch_counter += 1
            exp_batch_name = f"scan_{tag}_3strats_mu{mu_val}_k{k_val}"
            print(f"\n>>> Running {exp_id} batch {batch_counter}/{total_batches}: {exp_batch_name}")
            batch_start = time.perf_counter()

            run_experiment_batch(
                experiment_name=exp_batch_name,
                mu=mu_val,
                active_strategies=list(RULES_3),
                n_list=n_values,
                n_rounds=rounds_per_config,
                n_jobs=n_jobs,
                output_root=results_dir,
                K=k_val,
                max_episodes=max_episodes,
                converge_period=converge_period,
                eval_H=eval_h,
                beta=beta,
                save_training_data=False,
                **overrides,
            )

            print(f">>> Batch finished: {exp_batch_name} | elapsed {_fmt_duration(time.perf_counter() - batch_start)}")
            print(f">>> Total elapsed so far: {_fmt_duration(time.perf_counter() - overall_start)}")

    print("\n" + "=" * 50)
    print(f"All {exp_id} experiments completed.")
    print(f"End time: {datetime.now().isoformat(timespec='seconds')}")
    print(f"TOTAL TIME: {_fmt_duration(time.perf_counter() - overall_start)}")
