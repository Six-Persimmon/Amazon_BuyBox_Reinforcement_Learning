"""
exp11: seller-level reset in mixed markets, N = 3.

Three sellers, each choosing among Undercut / Match / Above. The four arms
differ only in how many sellers are reset-enabled:

    r000  no seller has reset
    r100  seller 0 has reset, sellers 1 and 2 do not
    r110  sellers 0 and 1 have reset, seller 2 does not
    r111  all three sellers have reset

In the mixed arms each seller type gets its own heuristic Q-initialization
(expected block profit against uniformly random rivals, computed per type).
Per-seller profits pi_0, pi_1, pi_2 in the output identify the two types:
seller 0 is always reset-enabled in r100/r110, seller 2 is always plain.

Grid: 10 mu x 10 K, 30 seeds per cell = 3,000 runs per arm, 12,000 in total.
Convergence rule and other settings as in exp10.

Env-var overrides (prefix PRICING_MARL_EXP11_): FILTER_MU, FILTER_K,
EXPERIMENT_SET (r000 / r100 / r110 / r111), ROUNDS_PER_CONFIG, MAX_EPISODES,
CONVERGE_PERIOD, EVAL_H, BETA, RESULTS_DIR, N_JOBS.
Output: data/results_exp11/scan_<tag>_3strats_mu<mu>_k<K>/N_3/
"""

from reset_exp_common import run_reset_experiment

N_VALUES = [3]
MU_VALUES = [0.04, 0.07, 0.1, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28, 0.31]
K_VALUES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
SET_TAGS = ["r000", "r100", "r110", "r111"]
ROUNDS_PER_CONFIG = 30

EXPERIMENT_SETS = {
    "r000": {"reset_by_seller": [0, 0, 0]},
    "r100": {"reset_by_seller": [1, 0, 0]},
    "r110": {"reset_by_seller": [1, 1, 0]},
    "r111": {"reset_by_seller": [1, 1, 1]},
}

if __name__ == "__main__":
    run_reset_experiment(
        exp_id="exp11",
        n_values=N_VALUES,
        mu_values=MU_VALUES,
        k_values=K_VALUES,
        experiment_sets=EXPERIMENT_SETS,
        rounds_per_config=ROUNDS_PER_CONFIG,
        max_episodes=2_000_000,
        converge_period=100_000,
        eval_h=10_000,
    )
