"""
exp12: robustness of exp10 to the reset target.

Same as the exp10 "rall" arm (all sellers reset-enabled, three rules), except
that a reset jumps to the grid point at the monopoly price p^M
(reset_target="monopoly") instead of the top grid point one step above it.
Answers "does the result depend on the size of the reset jump / on the imposed
price ceiling?".

Grid: N in {3, 10} x 10 mu x K = 30, 30 seeds per cell = 600 runs.
Compare against exp10 rall at the same (N, mu, K=30).

Env-var overrides (prefix PRICING_MARL_EXP12_): FILTER_N, FILTER_MU, FILTER_K,
ROUNDS_PER_CONFIG, MAX_EPISODES, CONVERGE_PERIOD, EVAL_H, BETA, RESULTS_DIR,
N_JOBS.
Output: data/results_exp12/scan_rallpm_3strats_mu<mu>_k30/N_<N>/
"""

from reset_exp_common import run_reset_experiment

N_VALUES = [3, 10]
MU_VALUES = [0.04, 0.07, 0.1, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28, 0.31]
K_VALUES = [30]
SET_TAGS = ["rallpm"]
ROUNDS_PER_CONFIG = 30

EXPERIMENT_SETS = {
    "rallpm": {"reset_by_seller": "all", "reset_target": "monopoly"},
}

if __name__ == "__main__":
    run_reset_experiment(
        exp_id="exp12",
        n_values=N_VALUES,
        mu_values=MU_VALUES,
        k_values=K_VALUES,
        experiment_sets=EXPERIMENT_SETS,
        rounds_per_config=ROUNDS_PER_CONFIG,
        max_episodes=2_000_000,
        converge_period=100_000,
        eval_h=10_000,
    )
