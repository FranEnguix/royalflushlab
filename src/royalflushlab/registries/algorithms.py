"""Algorithm registry: applicability metadata for every supported algorithm.

This is the single source of truth for which budgets apply, whether a
topology is required, which round coordinate an algorithm advances, and
which parameters its ``params`` mapping must/may contain. Nothing here
alters algorithm mathematics; it only describes structural applicability
used by validation, expansion, budgeting, and artifact writing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from royalflushlab.config.errors import ConfigValidationError

ALL_BUDGETS: tuple[str, ...] = (
    "training_examples",
    "algorithm_time_seconds",
    "communication_bytes",
    "message_count",
)
NON_COMMUNICATING_BUDGETS: tuple[str, ...] = ("training_examples", "algorithm_time_seconds")


def _positive_int(name: str, value: Any) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigValidationError(f"Algorithm parameter '{name}' must be a positive integer.")


def _unit_interval(
    name: str, value: Any, *, low_exclusive: bool = False, high_exclusive: bool = False
) -> None:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ConfigValidationError(f"Algorithm parameter '{name}' must be a number in [0, 1].")
    low_ok = value > 0 if low_exclusive else value >= 0
    high_ok = value < 1 if high_exclusive else value <= 1
    if not (low_ok and high_ok):
        raise ConfigValidationError(f"Algorithm parameter '{name}' must be in the range [0, 1].")


def _positive_number(name: str, value: Any) -> None:
    if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0:
        raise ConfigValidationError(f"Algorithm parameter '{name}' must be a positive number.")


def _similarity_function(name: str, value: Any) -> None:
    valid = {"cosine", "pearson", "euclidean"}
    if value not in valid:
        raise ConfigValidationError(f"Algorithm parameter '{name}' must be one of {sorted(valid)}.")


def _similarity_basis(name: str, value: Any) -> None:
    valid = ("initial_training", "model")
    if value not in valid:
        raise ConfigValidationError(f"Algorithm parameter '{name}' must be one of {list(valid)}.")


_PARAM_VALIDATORS: dict[str, Callable[[str, Any], None]] = {
    "mu": _positive_number,
    "consensus_iterations": _positive_int,
    "consensus_step_warmup_iterations": _positive_int,
    "bootstrap_epochs": _positive_int,
    "similarity_function": _similarity_function,
    "similarity_basis": _similarity_basis,
    "intra_coalition_probability": lambda n, v: _unit_interval(n, v),
    "kappa": lambda n, v: _unit_interval(n, v, low_exclusive=True),
    "tau": lambda n, v: _unit_interval(n, v),
    "distance_sensitivity": _positive_number,
    "minimum_exchange_probability": lambda n, v: _unit_interval(n, v),
    "exploration_rounds": _positive_int,
}


@dataclass(frozen=True)
class AlgorithmInfo:
    """Static applicability metadata about one registered algorithm."""

    key: str
    round_kind: str  # "global" or "local"
    requires_topology: bool
    required_params: tuple[str, ...] = field(default_factory=tuple)
    optional_params: tuple[str, ...] = field(default_factory=tuple)
    has_consensus_step_warmup: bool = False

    @property
    def applicable_budgets(self) -> tuple[str, ...]:
        if self.key in ("local", "centralized"):
            return NON_COMMUNICATING_BUDGETS
        return ALL_BUDGETS

    @property
    def required_budgets(self) -> tuple[str, ...]:
        """Budgets that a run must reach before it may end. Agents of ``swans``
        may send almost nothing, so waiting for its communication budgets could
        train far longer than the other algorithms, or never end."""
        return NON_COMMUNICATING_BUDGETS if self.key == "swans" else self.applicable_budgets

    def validate_params(self, params: dict[str, Any]) -> None:
        """Validate a resolved ``params`` mapping for this algorithm.

        Raises:
            ConfigValidationError: on a missing required parameter, an
                unknown parameter, or a parameter value outside its valid
                range.
        """
        allowed = set(self.required_params) | set(self.optional_params)
        unknown = set(params) - allowed
        if unknown:
            raise ConfigValidationError(
                f"Algorithm '{self.key}' does not accept parameter(s) {sorted(unknown)}; "
                f"allowed parameters are {sorted(allowed)}."
            )
        missing = set(self.required_params) - set(params)
        if missing:
            raise ConfigValidationError(
                f"Algorithm '{self.key}' requires parameter(s) {sorted(missing)}."
            )
        for name, value in params.items():
            validator = _PARAM_VALIDATORS.get(name)
            if validator is not None:
                validator(name, value)


ALGORITHM_REGISTRY: dict[str, AlgorithmInfo] = {
    "local": AlgorithmInfo(key="local", round_kind="global", requires_topology=False),
    "centralized": AlgorithmInfo(key="centralized", round_kind="global", requires_topology=False),
    "fedavg": AlgorithmInfo(key="fedavg", round_kind="global", requires_topology=False),
    "fedprox": AlgorithmInfo(
        key="fedprox", round_kind="global", requires_topology=False, required_params=("mu",)
    ),
    "col": AlgorithmInfo(
        key="col",
        round_kind="global",
        requires_topology=True,
        required_params=("consensus_iterations", "consensus_step_warmup_iterations"),
        has_consensus_step_warmup=True,
    ),
    "cowl": AlgorithmInfo(
        key="cowl",
        round_kind="global",
        requires_topology=True,
        required_params=("consensus_iterations",),
    ),
    "acol": AlgorithmInfo(
        key="acol",
        round_kind="local",
        requires_topology=True,
        required_params=("consensus_iterations", "consensus_step_warmup_iterations"),
        has_consensus_step_warmup=True,
    ),
    "acowl": AlgorithmInfo(
        key="acowl",
        round_kind="local",
        requires_topology=True,
        required_params=("consensus_iterations",),
    ),
    "swans": AlgorithmInfo(
        key="swans",
        round_kind="local",
        requires_topology=True,
        required_params=(
            "consensus_iterations",
            "consensus_step_warmup_iterations",
            "distance_sensitivity",
            "minimum_exchange_probability",
        ),
        optional_params=("exploration_rounds",),
        has_consensus_step_warmup=True,
    ),
    "sim_sacoal_kappa": AlgorithmInfo(
        key="sim_sacoal_kappa",
        round_kind="local",
        requires_topology=True,
        required_params=(
            "consensus_iterations",
            "consensus_step_warmup_iterations",
            "bootstrap_epochs",
            "similarity_function",
            "intra_coalition_probability",
            "kappa",
        ),
        optional_params=("similarity_basis",),
        has_consensus_step_warmup=True,
    ),
    "dis_sacoal_kappa": AlgorithmInfo(
        key="dis_sacoal_kappa",
        round_kind="local",
        requires_topology=True,
        required_params=(
            "consensus_iterations",
            "consensus_step_warmup_iterations",
            "bootstrap_epochs",
            "similarity_function",
            "intra_coalition_probability",
            "kappa",
        ),
        optional_params=("similarity_basis",),
        has_consensus_step_warmup=True,
    ),
    "sim_sacoal_tau": AlgorithmInfo(
        key="sim_sacoal_tau",
        round_kind="local",
        requires_topology=True,
        required_params=(
            "consensus_iterations",
            "consensus_step_warmup_iterations",
            "bootstrap_epochs",
            "similarity_function",
            "intra_coalition_probability",
            "tau",
        ),
        optional_params=("similarity_basis",),
        has_consensus_step_warmup=True,
    ),
    "dis_sacoal_tau": AlgorithmInfo(
        key="dis_sacoal_tau",
        round_kind="local",
        requires_topology=True,
        required_params=(
            "consensus_iterations",
            "consensus_step_warmup_iterations",
            "bootstrap_epochs",
            "similarity_function",
            "intra_coalition_probability",
            "tau",
        ),
        optional_params=("similarity_basis",),
        has_consensus_step_warmup=True,
    ),
    "sim_sacowal_kappa": AlgorithmInfo(
        key="sim_sacowal_kappa",
        round_kind="local",
        requires_topology=True,
        required_params=(
            "consensus_iterations",
            "bootstrap_epochs",
            "similarity_function",
            "intra_coalition_probability",
            "kappa",
        ),
        optional_params=("similarity_basis",),
    ),
    "dis_sacowal_kappa": AlgorithmInfo(
        key="dis_sacowal_kappa",
        round_kind="local",
        requires_topology=True,
        required_params=(
            "consensus_iterations",
            "bootstrap_epochs",
            "similarity_function",
            "intra_coalition_probability",
            "kappa",
        ),
        optional_params=("similarity_basis",),
    ),
    "sim_sacowal_tau": AlgorithmInfo(
        key="sim_sacowal_tau",
        round_kind="local",
        requires_topology=True,
        required_params=(
            "consensus_iterations",
            "bootstrap_epochs",
            "similarity_function",
            "intra_coalition_probability",
            "tau",
        ),
        optional_params=("similarity_basis",),
    ),
    "dis_sacowal_tau": AlgorithmInfo(
        key="dis_sacowal_tau",
        round_kind="local",
        requires_topology=True,
        required_params=(
            "consensus_iterations",
            "bootstrap_epochs",
            "similarity_function",
            "intra_coalition_probability",
            "tau",
        ),
        optional_params=("similarity_basis",),
    ),
}


def get_algorithm_info(key: str) -> AlgorithmInfo:
    """Resolve an algorithm identifier to its :class:`AlgorithmInfo`.

    Raises:
        ConfigValidationError: if ``key`` is not a registered algorithm.
    """
    try:
        return ALGORITHM_REGISTRY[key]
    except KeyError as exc:
        raise ConfigValidationError(
            f"Unknown algorithm '{key}'. Registered algorithms are {sorted(ALGORITHM_REGISTRY)}."
        ) from exc


def aggregation_kind_for_algorithm(key: str) -> str:
    """The ``global_metrics.csv`` ``aggregation`` value produced for this algorithm's
    model owner: ``centralized_model``, ``server_model``, or ``agent_mean``
    (covering the local/DFL model-owner case, which also has
    ``agent_weighted_mean``/``agent_min``/``agent_max`` rows)."""
    if key == "centralized":
        return "centralized_model"
    if key in ("fedavg", "fedprox"):
        return "server_model"
    return "agent_mean"


def model_owner_id_for_algorithm(key: str) -> str | None:
    """The single model-owner id for non-agent-owned algorithms, or ``None``
    when the algorithm has one model per agent."""
    if key == "centralized":
        return "centralized"
    if key in ("fedavg", "fedprox"):
        return "server"
    return None


ALGORITHM_DISPLAY_NAMES: dict[str, str] = {
    "local": "Local",
    "centralized": "Centralized",
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "col": "CoL",
    "cowl": "CowL",
    "acol": "ACoL",
    "acowl": "ACowL",
    "swans": "SWANS",
    "sim_sacoal_kappa": "Sim-SACoaL-κ",
    "dis_sacoal_kappa": "Dis-SACoaL-κ",
    "sim_sacoal_tau": "Sim-SACoaL-τ",
    "dis_sacoal_tau": "Dis-SACoaL-τ",
    "sim_sacowal_kappa": "Sim-SACowaL-κ",
    "dis_sacowal_kappa": "Dis-SACowaL-κ",
    "sim_sacowal_tau": "Sim-SACowaL-τ",
    "dis_sacowal_tau": "Dis-SACowaL-τ",
}


def display_name_for_algorithm(key: str) -> str:
    """Human-readable algorithm name (algorithms.tex naming), for plots/tables."""
    return ALGORITHM_DISPLAY_NAMES.get(key, key)


ALGORITHM_FAMILIES: dict[str, tuple[str, ...]] = {
    "baselines": ("local", "centralized"),
    "centralized_fl": ("fedavg", "fedprox"),
    "col_family": (
        "col",
        "acol",
        "swans",
        "sim_sacoal_kappa",
        "dis_sacoal_kappa",
        "sim_sacoal_tau",
        "dis_sacoal_tau",
    ),
    "cowl_family": (
        "cowl",
        "acowl",
        "sim_sacowal_kappa",
        "dis_sacowal_kappa",
        "sim_sacowal_tau",
        "dis_sacowal_tau",
    ),
    "sacoal": ("sim_sacoal_kappa", "dis_sacoal_kappa", "sim_sacoal_tau", "dis_sacoal_tau"),
    "sacowal": ("sim_sacowal_kappa", "dis_sacowal_kappa", "sim_sacowal_tau", "dis_sacowal_tau"),
    "col_vs_cowl": (
        "col",
        "acol",
        "sim_sacoal_kappa",
        "dis_sacoal_kappa",
        "sim_sacoal_tau",
        "dis_sacoal_tau",
        "cowl",
        "acowl",
        "sim_sacowal_kappa",
        "dis_sacowal_kappa",
        "sim_sacowal_tau",
        "dis_sacowal_tau",
    ),
    "sim_vs_dis_sacoal_kappa": ("sim_sacoal_kappa", "dis_sacoal_kappa"),
    "sim_vs_dis_sacoal_tau": ("sim_sacoal_tau", "dis_sacoal_tau"),
    "sim_vs_dis_sacowal_kappa": ("sim_sacowal_kappa", "dis_sacowal_kappa"),
    "sim_vs_dis_sacowal_tau": ("sim_sacowal_tau", "dis_sacowal_tau"),
    "sim_vs_dis": (
        "sim_sacoal_kappa",
        "dis_sacoal_kappa",
        "sim_sacoal_tau",
        "dis_sacoal_tau",
        "sim_sacowal_kappa",
        "dis_sacowal_kappa",
        "sim_sacowal_tau",
        "dis_sacowal_tau",
    ),
    "baselines_all": ("local", "centralized", "fedavg", "fedprox"),
    "col_family_with_baseline": (
        "fedavg",
        "col",
        "acol",
        "swans",
        "sim_sacoal_kappa",
        "dis_sacoal_kappa",
        "sim_sacoal_tau",
        "dis_sacoal_tau",
    ),
    "cowl_family_with_baseline": (
        "fedavg",
        "cowl",
        "acowl",
        "sim_sacowal_kappa",
        "dis_sacowal_kappa",
        "sim_sacowal_tau",
        "dis_sacowal_tau",
    ),
}
"""Groups of algorithms for smaller, easier-to-read comparison plots than a
full 16-line inter-family plot. ``baselines``/``centralized_fl``/
``col_family``/``cowl_family`` are the design doc's "Intra-family
comparison" level, each family's own auto-scaled axis with far fewer
overlapping lines. ``col_vs_cowl`` is a *cross*-family comparison: both
mixing-mechanism families together (epsilon-consensus vs.
Metropolis-Hastings-weighted), still excluding the baselines/centralized-FL
algorithms, so the two mechanisms can be compared directly against each
other without the full 16-algorithm plot's visual density.

``sim_vs_dis_*`` isolate exactly the orientation parameter ``eta``: each pair
holds the mixing mechanism and selection rule fixed and varies only
similarity- vs. dissimilarity-prioritizing partner selection, the controlled
comparison the design doc calls for when only one factor should differ.
``sim_vs_dis`` is the broader view across all eight coalition variants at
once.

``baselines_all`` combines the two non-DFL groups (local/centralized and
fedavg/fedprox) into the single "all baselines" view used by the
per-budget analysis layout. ``col_family_with_baseline``/
``cowl_family_with_baseline`` add ``fedavg`` (a common, well-understood
centralized reference point) alongside each DFL family, for the
per-budget "intra-family + baseline" comparison view -- distinct from the
plain ``col_family``/``cowl_family`` above, which stay DFL-only."""
