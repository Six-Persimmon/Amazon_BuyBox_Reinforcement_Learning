"""
exp10: seller-level reset, main sweep (replaces the old "4 rules" arm of exp02).

Every seller chooses among the same three rules (Undercut, Match, Above).
Reset is a seller attribute: a reset-enabled seller jumps to the top grid
point whenever the lowest competitor price is at the grid floor, whichever
rule it is running. Two arms, identical in every other respect:

    rall   all sellers reset-enabled      ("3 rules with reset")
    rnone  no seller reset-enabled        (the 3-rule baseline, rerun under
                                           the same convergence rule)

Grid: N in {2,3,5,7,10} x 10 mu x 10 K, 100 seeds per cell = 50,000 runs per arm.

Convergence: greedy policies unchanged for 100,000 consecutive episodes (the
Calvano et al. 2020 standard), not the 10,000 used in exp02. Reason: with
10,000, N=10 runs with reset stop at episode ~10,000 while the exploration
rate is still 0.90. Set PRICING_MARL_EXP10_CONVERGE_PERIOD=10000 to use the
old rule. See docs/MktSciMemo.md.

Env-var overrides (prefix PRICING_MARL_EXP10_): FILTER_N, FILTER_MU, FILTER_K,
EXPERIMENT_SET (rall / rnone), ROUNDS_PER_CONFIG, MAX_EPISODES,
CONVERGE_PERIOD, EVAL_H, BETA, RESULTS_DIR, N_JOBS.
Output: data/results_exp10/scan_<rall|rnone>_3strats_mu<mu>_k<K>/N_<N>/
"""

from reset_exp_common import run_reset_experiment

N_VALUES = [2, 3, 5, 7, 10]
MU_VALUES = [0.04, 0.07, 0.1, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28, 0.31]
K_VALUES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
SET_TAGS = ["rall", "rnone"]
ROUNDS_PER_CONFIG = 100

EXPERIMENT_SETS = {
    "rall": {"reset_by_seller": "all"},
    "rnone": {"reset_by_seller": None},
}

if __name__ == "__main__":
    run_reset_experiment(
        exp_id="exp10",
        n_values=N_VALUES,
        mu_values=MU_VALUES,
        k_values=K_VALUES,
        experiment_sets=EXPERIMENT_SETS,
        rounds_per_config=ROUNDS_PER_CONFIG,
        max_episodes=2_000_000,
        converge_period=100_000,
        eval_h=10_000,
    )
