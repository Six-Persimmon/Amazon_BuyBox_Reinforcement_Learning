"""
Validation for seller-level reset in the core engine (src/), added 2026-11-29.

Runnable directly (`python tests/test_seller_reset_engine.py`) or under pytest.
Lookup tables are written to a temporary directory, not to data/lookup_tables.

  1. With no reset flags the engine is unchanged: the lookup table equals a
     table built by the archived pre-change rule (plain rule functions).
  2. For every reset configuration (none / one / two / all sellers, N=3) the
     lookup path -- canonicalization within flag groups plus un-permutation --
     matches a direct simulation in the original seller order, for every
     state and every ordered rule profile.
  3. A reset-enabled seller running Undercut / Match behaves exactly like the
     legacy Undercut+Reset / Match+Reset rules.
  4. The per-seller heuristic Q-init equals a brute-force expectation over
     uniformly random rival rules, separately for each seller.
  5. Price-path facts the paper's Proposition 2 relies on: all sellers reset
     -> a Match-to-Undercut deviation cycles; one reset seller facing two
     plain Matchers -> it is stranded at the ceiling while they sit on the floor.
  6. reset_target="monopoly" sends resets to the p^M grid point.
  7. A short end-to-end learning run works for a mixed market.
  8. (If the stored paper data is present) a baseline run is reproduced
     exactly.
"""

import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.agent import (
    calculate_heuristic_init_values,
    calculate_heuristic_init_values_by_seller,
)
from src.config import Config
from src.environment import PricingEnvironment, get_demand_and_profit_static
from src.simulation import run_simulation
from src.strategies import (
    ACT_ABOVE,
    ACT_MATCH,
    ACT_MATCH_RESET,
    ACT_UNDER_RESET,
    ACT_UNDERCUT,
    get_strategy_function,
)

RULES = [ACT_UNDERCUT, ACT_MATCH, ACT_ABOVE]
U, M, A = 0, 1, 2  # action indices into RULES
_TMP = Path(tempfile.mkdtemp(prefix="seller_reset_lookup_"))


def _env(N=3, mu=0.13, K=30, **kw):
    cfg = Config(num_sellers=N, num_grids=10, mu=mu, K=K, active_strategies=list(RULES), **kw)
    cfg.lookup_dir = _TMP
    return cfg, PricingEnvironment(cfg)


def _direct_block(env, cfg, state, actions, path=False):
    """Independent K-step simulation in the original seller order."""
    flags = cfg.get_reset_flags()
    target = cfg.get_reset_target_idx()
    idx = [state] * cfg.num_sellers
    cum = np.zeros(cfg.num_sellers)
    hist = []
    for _ in range(cfg.K):
        nxt = []
        for i in range(cfg.num_sellers):
            om = min(idx[:i] + idx[i + 1:])
            if flags[i] and om == 0:
                nxt.append(target)
            else:
                nxt.append(get_strategy_function(cfg.active_strategies[actions[i]])(idx[i], om, cfg.num_grids))
        idx = nxt
        cum += get_demand_and_profit_static(
            [env.price_grid[j] for j in idx], cfg.a_val, cfg.mu, cfg.a0, cfg.c_val
        )
        hist.append(tuple(idx))
    if path:
        return hist
    return cum / cfg.K, min(idx)


def test_no_reset_is_unchanged():
    cfg, env = _env()
    assert env.reset_flags == (0, 0, 0)
    assert cfg.get_reset_string() == ""
    for state in range(cfg.num_grids):
        for actions in itertools.product(range(3), repeat=3):
            profits, nxt, _, _ = env.step(state, list(actions))
            ref_profits, ref_nxt = _direct_block(env, cfg, state, actions)
            assert nxt == ref_nxt
            # tolerance only for float summation order (canonical vs original seller order);
            # bit-for-bit equality with the pre-change engine is checked in
            # test_reproduces_stored_baseline_run
            assert np.allclose(profits, ref_profits, atol=1e-12, rtol=0), (state, actions)
    print("  [ok] no reset: lookup table matches plain-rule dynamics")


def test_lookup_matches_direct_simulation_all_configs():
    for flags in ([1, 1, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 1]):
        cfg, env = _env(reset_by_seller=flags)
        for state in range(cfg.num_grids):
            for actions in itertools.product(range(3), repeat=3):
                profits, nxt, _, _ = env.step(state, list(actions))
                ref_profits, ref_nxt = _direct_block(env, cfg, state, actions)
                assert nxt == ref_nxt, (flags, state, actions)
                assert np.allclose(profits, ref_profits, atol=1e-12, rtol=0), (flags, state, actions)
                # detailed (evaluation) path returns the same next state
                assert env.step(state, list(actions), return_details=True)[1] == ref_nxt
        print(f"  [ok] reset_by_seller={flags}: lookup == direct simulation (270 cases)")
    cfg_all, _ = _env(reset_by_seller="all")
    assert cfg_all.get_reset_flags() == (1, 1, 1)


def test_matches_legacy_reset_rules():
    """Seller-level reset on Undercut/Match == the legacy U+Reset / M+Reset rule ids."""
    cfg_new, env_new = _env(reset_by_seller="all")
    cfg_old = Config(num_sellers=3, num_grids=10, mu=0.13, K=30,
                     active_strategies=[ACT_UNDER_RESET, ACT_MATCH_RESET])
    cfg_old.lookup_dir = _TMP
    env_old = PricingEnvironment(cfg_old)
    for state in range(10):
        for actions in itertools.product((U, M), repeat=3):
            p_new, n_new, _, _ = env_new.step(state, list(actions))
            p_old, n_old, _, _ = env_old.step(state, list(actions))
            assert n_new == n_old and np.array_equal(p_new, p_old)
    print("  [ok] reset-enabled Undercut/Match == legacy Undercut+Reset / Match+Reset")


def test_q_init_per_seller():
    for flags in ([1, 0, 0], [1, 1, 0]):
        cfg, env = _env(reset_by_seller=flags)
        inits = calculate_heuristic_init_values_by_seller(env, cfg)
        for seller in range(3):
            ref = np.zeros((cfg.num_grids, 3))
            others = [j for j in range(3) if j != seller]
            for state in range(cfg.num_grids):
                for a in range(3):
                    vals = []
                    for rival in itertools.product(range(3), repeat=2):
                        actions = [0, 0, 0]
                        actions[seller] = a
                        actions[others[0]], actions[others[1]] = rival
                        vals.append(_direct_block(env, cfg, state, actions)[0][seller])
                    ref[state, a] = np.mean(vals)
            assert np.allclose(inits[seller], ref / (1 - cfg.gamma), atol=1e-10, rtol=0), (flags, seller)
        # same-type sellers share a prior; different types do not
        same = [i for i in range(3) if flags[i] == flags[0]]
        assert all(np.array_equal(inits[i], inits[same[0]]) for i in same)
        try:
            calculate_heuristic_init_values(env, cfg)
            raise AssertionError("pooled init should refuse a mixed market")
        except ValueError:
            pass
        print(f"  [ok] reset_by_seller={flags}: per-seller Q-init == brute-force expectation")
    cfg, env = _env(reset_by_seller="all")
    inits = calculate_heuristic_init_values_by_seller(env, cfg)
    assert all(np.array_equal(q, calculate_heuristic_init_values(env, cfg)) for q in inits)


def test_price_paths():
    # all reset: Match -> Undercut deviation produces a repeating cycle
    cfg, env = _env(reset_by_seller="all")
    hist = _direct_block(env, cfg, 8, [U, M, M], path=True)
    assert hist[14] == (0, 1, 1) and hist[15] == (0, 9, 9) and hist[16] == (8, 9, 9), hist[13:18]
    assert hist[17] == hist[1] == (7, 7, 7) or hist[17] == (8, 8, 8), hist[17]
    assert max(min(h) for h in hist[16:]) >= 7  # prices recover after hitting the floor
    # one reset seller vs two plain Matchers: stranded at the ceiling, rivals on the floor
    cfg, env = _env(reset_by_seller=[1, 0, 0])
    hist = _direct_block(env, cfg, 8, [U, M, M], path=True)
    assert hist[-1] == (9, 0, 0), hist[-1]
    # two reset sellers and one plain Matcher: the market still recovers
    cfg, env = _env(reset_by_seller=[1, 1, 0])
    hist = _direct_block(env, cfg, 8, [U, M, M], path=True)
    assert max(min(h) for h in hist[16:]) >= 7
    print("  [ok] price paths: cycle (all reset), stranded resetter (1 of 3), recovery (2 of 3)")


def test_reset_target_monopoly():
    cfg, env = _env(reset_by_seller="all", reset_target="monopoly")
    assert cfg.get_reset_target_idx() == 8 and cfg.get_reset_string() == "_rst111_rtM"
    hist = _direct_block(env, cfg, 0, [M, M, M], path=True)
    assert hist[0] == (8, 8, 8) and hist[-1] == (8, 8, 8)
    profits, nxt, _, _ = env.step(0, [M, M, M])
    assert nxt == 8
    cfg2, _ = _env(reset_by_seller="all")
    assert cfg2.get_reset_string() == "_rst111"
    print("  [ok] reset_target='monopoly' resets to the p^M grid point")


def test_end_to_end_mixed_market():
    cfg, _ = _env(reset_by_seller=[1, 1, 0], max_episodes=3000, converge_period=500, eval_H=120)
    np.random.seed(0)
    df, q = run_simulation(cfg, run_id=0, disable_tqdm=True, return_q_snapshot=True)
    assert len(df) == 120 and {"delta", "price_min", "a_0", "p_2", "pi_1"} <= set(df.columns)
    assert set(q["qtable_type"]) == {"init", "final"}
    init = q[q.qtable_type == "init"].pivot_table(index=["state_idx", "action_idx"], columns="seller_id", values="q_value")
    assert np.allclose(init[0], init[1]) and not np.allclose(init[0], init[2])
    print("  [ok] end-to-end run for a mixed market (2 reset sellers, 1 plain)")


def test_reproduces_stored_baseline_run():
    import json
    import pandas as pd
    folder = project_root / "data" / "results" / "scan_3strats_mu0.25_k30"
    stored = folder / "N_3" / "run_0.parquet"
    if not stored.exists():
        print("  [skip] stored baseline run not present on this machine")
        return
    raw = json.loads((folder / "Config_N_3.json").read_text())
    keep = {k: v for k, v in raw.items()
            if k in Config.__dataclass_fields__ and k not in {"base_dir", "data_dir", "lookup_dir", "results_dir"}}
    cfg = Config(**keep)
    cfg.lookup_dir = _TMP
    np.random.seed(0)
    df = run_simulation(cfg, run_id=0, disable_tqdm=True)
    old = pd.read_parquet(stored)
    assert list(df.columns) == list(old.columns) and len(df) == len(old)
    assert int(df["episode"].iloc[0]) == int(old["episode"].iloc[0])
    for col in df.columns:
        assert np.array_equal(df[col].to_numpy(), old[col].to_numpy()), col
    print("  [ok] stored paper run (3strats, N=3, mu=0.25, K=30, seed 0) reproduced exactly")


if __name__ == "__main__":
    print("Seller-level reset engine validation")
    test_no_reset_is_unchanged()
    test_lookup_matches_direct_simulation_all_configs()
    test_matches_legacy_reset_rules()
    test_q_init_per_seller()
    test_price_paths()
    test_reset_target_monopoly()
    test_end_to_end_mixed_market()
    test_reproduces_stored_baseline_run()
    print("ALL PASSED")
