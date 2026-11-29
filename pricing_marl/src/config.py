from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union
# Import constants
from src.strategies import ACT_UNDERCUT, ACT_MATCH, ACT_ABOVE, ACT_UNDER_RESET, ACT_MATCH_RESET

@dataclass
class Config:
    """
    Configuration object.
    """
    # --- System Dimensions ---
    num_sellers: int = 4
    num_grids: int = 10
    
    # Active Strategies (List of Integers)
    active_strategies: List[int] = field(default_factory=lambda: [
        ACT_UNDERCUT, 
        ACT_MATCH, 
        ACT_ABOVE, 
        ACT_UNDER_RESET, 
        ACT_MATCH_RESET
    ])

    # --- Seller-level reset (added 2026-11-29) ---
    # Reset is an attribute of the seller, not a fourth rule. A reset-enabled
    # seller jumps to the reset target whenever the lowest competitor price is
    # at the grid floor, whichever rule (Undercut / Match / Above) it is running.
    #   None or "none": no seller has reset (baseline; behaviour unchanged)
    #   "all":          every seller has reset
    #   list of 0/1:    one flag per seller, length num_sellers (mixed markets)
    reset_by_seller: Optional[Union[str, List[int]]] = None
    # Where a reset-enabled seller jumps to:
    #   "ceiling":  the top grid point (default)
    #   "monopoly": the grid point at p^M (num_grids - 2)
    reset_target: str = "ceiling"

    # --- Economic Parameters ---
    a_val: float = 2.0
    c_val: float = 1.0
    a0: float = 0.0
    mu: float = 0.02
    xi: float = 0.1

    # --- Reinforcement Learning ---
    alpha: float = 0.15
    gamma: float = 0.95
    # T: int = 1_000_000
    max_episodes: int = 5_000_000
    beta: Optional[float] = None

    # Exploration sampling distribution over active_strategies (same order).
    # None = uniform (baseline behavior). Used by exp06 robustness check.
    exploration_weights: Optional[List[float]] = None
    
    # Convergence Threshold. Number of consecutive periods with unchanged policy.
    converge_period: int = 10_000

    # --- Lookup Table ---
    K: int = 50

    # --- Evaluation Phase Parameters ---
    eval_H : int = 2_000

    # --- whether to save training data. If False, only save Evaluation ---
    save_training_data: bool = False

    # --- Paths ---
    base_dir: Path = field(init=False)
    data_dir: Path = field(init=False)
    lookup_dir: Path = field(init=False)
    results_dir: Path = field(init=False)

    def __post_init__(self):
        self.base_dir = Path(__file__).resolve().parent.parent
        self.data_dir = self.base_dir / "data"
        self.lookup_dir = self.data_dir / "lookup_tables"
        self.results_dir = self.data_dir / "results"
        
        self.lookup_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        if self.beta is None:
            self.beta = 1e-5  # Default small decay rate 10 / 1,000,000

    @property
    def num_actions(self) -> int:
        return len(self.active_strategies)

    def get_reset_flags(self) -> tuple:
        """
        Per-seller reset flags as a tuple of 0/1 with length num_sellers.
        Validated here (not in __post_init__) because the runner sets fields
        with setattr after construction.
        """
        spec = self.reset_by_seller
        if spec is None or (isinstance(spec, str) and spec.lower() == "none"):
            return tuple([0] * self.num_sellers)
        if isinstance(spec, str):
            if spec.lower() == "all":
                return tuple([1] * self.num_sellers)
            raise ValueError(
                f"reset_by_seller must be None, 'none', 'all', or a list of 0/1; got '{spec}'."
            )
        flags = tuple(int(bool(x)) for x in spec)
        if len(flags) != self.num_sellers:
            raise ValueError(
                f"reset_by_seller has length {len(flags)} but num_sellers is {self.num_sellers}."
            )
        return flags

    def get_reset_target_idx(self) -> int:
        """Grid index a reset-enabled seller jumps to."""
        if self.reset_target == "ceiling":
            return self.num_grids - 1
        if self.reset_target == "monopoly":
            return self.num_grids - 2
        raise ValueError(
            f"reset_target must be 'ceiling' or 'monopoly'; got '{self.reset_target}'."
        )

    def get_reset_string(self) -> str:
        """
        Cache-key suffix for lookup tables. Empty when no seller has reset, so
        every pre-existing lookup table keeps its filename. The table depends
        only on the multiset of flags, hence the sorted string.
        """
        flags = self.get_reset_flags()
        if not any(flags):
            return ""
        suffix = "_rst" + "".join(str(f) for f in sorted(flags))
        if self.reset_target != "ceiling":
            suffix += "_rtM"
        return suffix

    def get_strategy_string(self) -> str:
        """
        Returns a string representation of active strategy IDs in EXACT order.
        Example: "0_1_3" vs "1_0_3" will be different files.
        """
        # [FIX] Do NOT sort. Keep the order to ensure Action Index 0 maps to the same strategy 
        # as when the table was computed.
        return "_".join(map(str, self.active_strategies))