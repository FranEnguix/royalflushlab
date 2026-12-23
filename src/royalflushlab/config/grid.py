"""Grid template parsing and combinatorial expansion into concrete experiments.

Expansion rule (design doc / template comments): a scalar is one choice; a
list is a sweep axis whose alternatives are cross-multiplied; a mapping is
expanded as the cartesian product of its own keys' expansions. This applies
uniformly and recursively to every field. The one documented exception is
that ``topology`` is only crossed with algorithms that require a
communication graph; topology-free algorithms are expanded once regardless
of how many topology alternatives the grid declares.
"""

from __future__ import annotations

import ast
import itertools
import uuid
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas._util import check_keys, require_mapping
from royalflushlab.config.schemas.evaluation_policy import EvaluationPolicy
from royalflushlab.config.schemas.experiment import CONCRETE_SCHEMA_VERSION, ConcreteExperiment
from royalflushlab.config.schemas.project_runtime import ProjectConfig, RuntimeConfig
from royalflushlab.config.schemas.topology import TopologyConfig
from royalflushlab.registries.algorithms import get_algorithm_info
from royalflushlab.topology.build import TopologyBuildError
from royalflushlab.topology.configured import build_configured_graph
from royalflushlab.topology.custom import CustomTopologyError

_GRID_EXPRESSION_BINOPS: dict[type, Any] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.FloorDiv: lambda a, b: a // b,
}

# Every name a grid expression may bind to, regardless of whether it is
# actually available in a given context -- used only to decide whether a
# string value is even worth attempting to parse as an expression (see
# _resolve_grid_expression). An unbound-but-referenced name (e.g.
# 'graph_diameter' for a topology-free algorithm) is a clear
# ConfigValidationError, never a silent passthrough that would surface as a
# confusing type error much later.
_RESERVED_GRID_EXPRESSION_NAMES = ("num_agents", "graph_diameter", "num_edges")


def _eval_grid_expression_ast(node: ast.expr, *, bindings: dict[str, int]) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in bindings:
            return bindings[node.id]
        raise ValueError(f"name {node.id!r} is not available in this context")
    if isinstance(node, ast.BinOp) and type(node.op) in _GRID_EXPRESSION_BINOPS:
        left = _eval_grid_expression_ast(node.left, bindings=bindings)
        right = _eval_grid_expression_ast(node.right, bindings=bindings)
        return int(_GRID_EXPRESSION_BINOPS[type(node.op)](left, right))
    raise ValueError(f"unsupported expression node {ast.dump(node)!r}")


def _resolve_grid_expression(value: Any, *, bindings: dict[str, int]) -> Any:
    """A grid value may be a small arithmetic expression over one or more
    bound names (e.g. ``"num_agents * 2"``, ``"2 * (num_agents // 4)"``,
    or -- for a topology-requiring algorithm, once its concrete topology is
    known -- ``"graph_diameter"``) instead of a literal number, so a param
    like ``consensus_iterations`` or a topology's ``k`` can scale with the
    combination instead of needing one literal value per swept alternative.
    Resolved once this combination's ``bindings`` are known.

    Only ``+``, ``-``, ``*``, ``//`` (floor division), parentheses, integer
    literals, and bound names are accepted -- deliberately not ``/`` (true
    division), since it would produce a float where every consumer of
    these fields requires an int, and nothing else (no function calls,
    attributes, or other names), so this can never evaluate arbitrary code.

    A value that is not a string, or a string that does not mention any
    :data:`_RESERVED_GRID_EXPRESSION_NAMES` name at all, passes through
    completely unchanged (this is the common case: a plain literal, or an
    unrelated string param such as ``similarity_function: cosine``).
    """
    if not isinstance(value, str) or not any(
        name in value for name in _RESERVED_GRID_EXPRESSION_NAMES
    ):
        return value
    try:
        tree = ast.parse(value, mode="eval")
        return _eval_grid_expression_ast(tree.body, bindings=bindings)
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        raise ConfigValidationError(
            f"Invalid grid expression {value!r}: {exc}. Only +, -, *, // and parentheses over "
            f"integer literals and {sorted(bindings)} are supported in this context."
        ) from exc


def _resolve_grid_expressions(node: Any, *, bindings: dict[str, int]) -> Any:
    """Recursively applies :func:`_resolve_grid_expression` through any
    nested mapping/list structure (e.g. an algorithm's ``params`` or a
    topology's fields)."""
    if isinstance(node, dict):
        return {k: _resolve_grid_expressions(v, bindings=bindings) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve_grid_expressions(v, bindings=bindings) for v in node]
    return _resolve_grid_expression(node, bindings=bindings)


def _mentions(node: Any, name: str) -> bool:
    """Whether any string nested in ``node`` refers to ``name``."""
    if isinstance(node, dict):
        return any(_mentions(value, name) for value in node.values())
    if isinstance(node, list):
        return any(_mentions(value, name) for value in node)
    return isinstance(node, str) and name in node


def _resolve_num_edges(topo_raw: dict[str, Any], *, num_agents: int) -> int:
    """Connections in one resolved topology, to bind ``num_edges``. Rewiring a
    ``small_world`` graph moves connections without adding or removing any, so
    this holds for every seed of a ``per_run`` topology too."""
    try:
        graph = build_configured_graph(TopologyConfig.from_dict(topo_raw), num_agents=num_agents)
    except (TopologyBuildError, CustomTopologyError) as exc:
        raise ConfigValidationError(f"Cannot resolve num_edges: {exc}") from exc
    return int(graph.number_of_edges())


def _resolve_graph_diameter(topo_raw: dict[str, Any], *, num_agents: int) -> int:
    """Builds the concrete graph for one resolved topology definition
    (deterministic given ``(name/path, num_agents, k, p, seed)``, no disk
    I/O needed at grid-expansion time) and returns its diameter, to bind
    ``graph_diameter`` for algorithm-param expressions.

    Raises:
        ConfigValidationError: if the topology cannot be built, or (fixed
            vs. per-run seeding) uses ``seed_policy: per_run`` -- a
            ``small_world`` topology's structure (and hence diameter) can
            then differ across run seeds within one concrete experiment,
            which has exactly one resolved ``graph_diameter``-derived value
            shared by every seed, so an unrepresentative single-seed
            diameter is never silently used.
    """
    topology = TopologyConfig.from_dict(topo_raw)
    if topology.source == "generated" and topology.seed_policy == "per_run":
        raise ConfigValidationError(
            "graph_diameter requires topology.seed_policy: fixed -- a per_run small_world "
            "topology's diameter can differ across seeds within one concrete experiment, "
            "which has exactly one resolved graph_diameter-derived value for every seed."
        )
    try:
        graph = build_configured_graph(topology, num_agents=num_agents)
    except (TopologyBuildError, CustomTopologyError) as exc:
        raise ConfigValidationError(f"Cannot resolve graph_diameter: {exc}") from exc
    return int(nx.diameter(graph))


GRID_SCHEMA_VERSION = 1

_TOP_LEVEL_ALLOWED = {"schema_version", "project", "runtime", "grid"}
_TOP_LEVEL_REQUIRED = _TOP_LEVEL_ALLOWED
_GRID_ALLOWED = {
    "workload",
    "data_distribution",
    "num_agents",
    "training",
    "budgets",
    "topology",
    "algorithm",
}
_GRID_REQUIRED = _GRID_ALLOWED - {"topology"}


def expand_value(value: Any) -> list[Any]:
    """Recursively expand one grid value into its resolved alternatives."""
    if isinstance(value, list):
        alternatives: list[Any] = []
        for item in value:
            alternatives.extend(expand_value(item))
        return alternatives
    if isinstance(value, dict):
        return expand_mapping(value)
    return [value]


def expand_mapping(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    """Cartesian-product-expand every key of ``mapping`` into resolved dicts."""
    if not mapping:
        return [{}]
    keys = list(mapping.keys())
    axes = [expand_value(mapping[key]) for key in keys]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*axes)]


def _algorithm_name(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        name = raw.get("name")
        if isinstance(name, str):
            return name
    raise ConfigValidationError(
        f"Grid 'algorithm' entry must be a string or a mapping with 'name', got {raw!r}."
    )


def _label(
    *,
    workload_raw: dict[str, Any],
    num_agents_val: Any,
    algo_name: str,
    topo_raw: dict[str, Any] | None,
) -> str:
    dataset_name = workload_raw.get("dataset", {}).get("name", "?")
    model_name = workload_raw.get("model", {}).get("name", "?")
    topo_name = topo_raw.get("name", topo_raw.get("path")) if topo_raw else None
    return (
        f"dataset={dataset_name}, model={model_name}, num_agents={num_agents_val}, "
        f"algorithm={algo_name}, topology={topo_name}"
    )


@dataclass
class GridExpansionResult:
    valid: list[ConcreteExperiment] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    """List of ``(combination_label, reason)`` pairs."""


def parse_grid_document(raw: Any) -> tuple[ProjectConfig, RuntimeConfig, dict[str, Any]]:
    """Validate and split the top-level grid document.

    Returns the parsed ``project`` and ``runtime`` sections plus the raw,
    key-validated ``grid`` mapping (still containing unexpanded sweep lists).
    """
    mapping = require_mapping(raw, context="grid document")
    check_keys(
        mapping, allowed=_TOP_LEVEL_ALLOWED, required=_TOP_LEVEL_REQUIRED, context="grid document"
    )

    schema_version = mapping["schema_version"]
    if schema_version != GRID_SCHEMA_VERSION:
        raise ConfigValidationError(
            f"grid document.schema_version must be {GRID_SCHEMA_VERSION}, got {schema_version!r}."
        )
    project = ProjectConfig.from_dict(mapping["project"], context="grid document.project")
    runtime = RuntimeConfig.from_dict(mapping["runtime"], context="grid document.runtime")

    grid_raw = require_mapping(mapping["grid"], context="grid document.grid")
    check_keys(
        grid_raw, allowed=_GRID_ALLOWED, required=_GRID_REQUIRED, context="grid document.grid"
    )
    return project, runtime, grid_raw


def expand_grid(raw: Any) -> GridExpansionResult:
    """Expand a parsed grid YAML document into concrete experiments.

    Every resolved combination is validated by constructing a
    :class:`ConcreteExperiment` from its assembled raw mapping, which reuses
    the exact same validation path used for round-tripping concrete YAML
    files. Invalid combinations are reported in
    :attr:`GridExpansionResult.skipped`; callers decide whether to raise
    (default, transactional expansion) or proceed with only the valid ones
    (``--skip-invalid``).
    """
    project, runtime, grid_raw = parse_grid_document(raw)

    workload_alts = expand_value(grid_raw["workload"])
    distribution_alts = expand_value(grid_raw["data_distribution"])
    num_agents_alts = expand_value(grid_raw["num_agents"])
    training_alts = expand_value(grid_raw["training"])
    budgets_alts = expand_value(grid_raw["budgets"])
    algorithm_alts = expand_value(grid_raw["algorithm"])
    topology_alts: list[dict[str, Any] | None] = (
        expand_value(grid_raw["topology"]) if "topology" in grid_raw else []
    )

    evaluation_policy_dict = EvaluationPolicy.default().to_dict()
    project_dict = project.to_dict()
    runtime_dict = runtime.to_dict()

    result = GridExpansionResult()
    seen_experiment_ids: set[str] = set()

    for (
        workload_raw,
        distribution_raw,
        num_agents_val,
        training_raw,
        budgets_raw,
    ) in itertools.product(
        workload_alts, distribution_alts, num_agents_alts, training_alts, budgets_alts
    ):
        for raw_algo_raw in algorithm_alts:
            try:
                algo_name = _algorithm_name(raw_algo_raw)
                requires_topology = get_algorithm_info(algo_name).requires_topology
            except ConfigValidationError as exc:
                label = _label(
                    workload_raw=workload_raw,
                    num_agents_val=num_agents_val,
                    algo_name=str(raw_algo_raw),
                    topo_raw=None,
                )
                result.skipped.append((label, str(exc)))
                continue

            topo_iter: list[dict[str, Any] | None] = (
                topology_alts if (requires_topology and topology_alts) else [None]
            )
            for raw_topo_raw in topo_iter:
                topo_raw: dict[str, Any] | None = None
                try:
                    topo_raw = (
                        _resolve_grid_expressions(
                            raw_topo_raw, bindings={"num_agents": num_agents_val}
                        )
                        if raw_topo_raw is not None
                        else None
                    )
                    # algo_raw's own expressions are resolved only now, once
                    # this combination's topology (and hence its diameter,
                    # if this algorithm's params reference it) is known --
                    # they cannot be resolved before the topology loop even
                    # starts (unlike num_agents, which is always known).
                    bindings: dict[str, int] = {"num_agents": num_agents_val}
                    # Bound only when used: a per_run topology has no single
                    # diameter, and must still be accepted without one.
                    if topo_raw is not None and _mentions(raw_algo_raw, "num_edges"):
                        bindings["num_edges"] = _resolve_num_edges(
                            topo_raw, num_agents=num_agents_val
                        )
                    if topo_raw is not None and _mentions(raw_algo_raw, "graph_diameter"):
                        bindings["graph_diameter"] = _resolve_graph_diameter(
                            topo_raw, num_agents=num_agents_val
                        )
                    algo_raw = _resolve_grid_expressions(raw_algo_raw, bindings=bindings)
                except ConfigValidationError as exc:
                    label = _label(
                        workload_raw=workload_raw,
                        num_agents_val=num_agents_val,
                        algo_name=algo_name,
                        topo_raw=topo_raw if topo_raw is not None else raw_topo_raw,
                    )
                    result.skipped.append((label, str(exc)))
                    continue
                label = _label(
                    workload_raw=workload_raw,
                    num_agents_val=num_agents_val,
                    algo_name=algo_name,
                    topo_raw=topo_raw,
                )
                # uuid7 is a Python 3.14 stdlib addition not yet modeled by the
                # typeshed profile for the mypy `python_version` pin (see
                # docs/design_decisions.md); it exists and is used at runtime.
                experiment_id = str(uuid.uuid7())  # type: ignore[attr-defined]
                while (
                    experiment_id in seen_experiment_ids
                ):  # pragma: no cover - astronomically rare
                    experiment_id = str(uuid.uuid7())  # type: ignore[attr-defined]
                seen_experiment_ids.add(experiment_id)

                candidate: dict[str, Any] = {
                    "schema_version": CONCRETE_SCHEMA_VERSION,
                    "experiment_id": experiment_id,
                    "project": project_dict,
                    "runtime": runtime_dict,
                    "workload": workload_raw,
                    "data_distribution": distribution_raw,
                    "num_agents": num_agents_val,
                    "training": training_raw,
                    "budgets": budgets_raw,
                    "algorithm": algo_raw,
                    "evaluation_policy": evaluation_policy_dict,
                }
                if topo_raw is not None:
                    candidate["topology"] = topo_raw

                try:
                    experiment = ConcreteExperiment.from_dict(candidate)
                except ConfigValidationError as exc:
                    result.skipped.append((label, str(exc)))
                    continue
                result.valid.append(experiment)

    return result
