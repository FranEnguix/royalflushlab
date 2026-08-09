"""Topology generation and rendering for the ``gen-graph`` CLI command."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import typer

from royalflushlab.topology.build import (
    GENERATED_TOPOLOGY_NAMES,
    TopologyBuildError,
    build_topology,
    graph_basename,
)
from royalflushlab.topology.graph_report import write_graph_properties_report
from royalflushlab.topology.render import render_all


def _graphs_structurally_equal(a: nx.Graph, b: nx.Graph) -> bool:
    return set(a.nodes) == set(b.nodes) and {frozenset(e) for e in a.edges()} == {
        frozenset(e) for e in b.edges()
    }


def resolve_generated_graph(
    *,
    topology: str,
    num_agents: int,
    seed: int | None,
    k: int | None,
    p: float | None,
    output_dir: Path,
) -> nx.Graph:
    """Build (or reuse) a generated topology, writing GML/PDF/HTML as needed.

    Raises:
        TopologyBuildError: on invalid parameters, or if an existing GML file
            at the documented filename does not structurally match the
            requested definition.
    """
    if topology not in GENERATED_TOPOLOGY_NAMES:
        raise TopologyBuildError(
            f"Unknown topology '{topology}'; expected one of {list(GENERATED_TOPOLOGY_NAMES)}."
        )
    if topology != "small_world" and (k is not None or p is not None):
        raise TopologyBuildError("'k' and 'p' are only valid for the small_world topology.")
    if topology == "small_world" and seed is None:
        raise TopologyBuildError("small_world topology requires a 'seed'.")

    graph = build_topology(topology, num_agents, k=k, p=p, seed=seed)

    basename = graph_basename(topology, num_agents, k=k, p=p, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    gml_path = output_dir / f"{basename}.gml"

    if gml_path.exists():
        existing = nx.read_gml(gml_path)
        if not _graphs_structurally_equal(existing, graph):
            raise TopologyBuildError(
                f"Existing graph file '{gml_path}' does not match the requested topology "
                "definition; refusing to overwrite it."
            )
        pdf_path = output_dir / f"{basename}.pdf"
        html_path = output_dir / f"{basename}.html"
        if pdf_path.exists() and html_path.exists():
            write_graph_properties_report(existing, basename=basename, output_dir=output_dir)
            return existing

    render_all(graph, output_dir, basename)
    write_graph_properties_report(graph, basename=basename, output_dir=output_dir)
    return graph


def generate_and_render(
    *,
    topology: str,
    num_agents: int,
    seed: int | None,
    k: int | None,
    p: float | None,
    output_dir: Path,
) -> None:
    """CLI entry point: generate a topology and write GML/PDF/HTML, or reuse a match."""
    gml_path = output_dir / f"{graph_basename(topology, num_agents, k=k, p=p, seed=seed)}.gml"
    already_existed = gml_path.exists()
    try:
        resolve_generated_graph(
            topology=topology, num_agents=num_agents, seed=seed, k=k, p=p, output_dir=output_dir
        )
    except TopologyBuildError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    if already_existed:
        typer.echo(f"Reusing existing matching graph '{gml_path}'.")
    else:
        typer.echo(
            f"Wrote '{gml_path}', '{gml_path.with_suffix('.pdf')}', "
            f"'{gml_path.with_suffix('.html')}'."
        )
