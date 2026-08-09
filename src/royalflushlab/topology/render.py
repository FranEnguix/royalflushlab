"""GML/HTML/PDF rendering for a topology graph.

GML is the canonical, reloadable representation. HTML (interactive, via
pyvis) and PDF (static, via plotly/kaleido) are diagnostic renderings; both
show each node's internal identifier and display label.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import plotly.graph_objects as go
from pyvis.network import Network


def write_gml(graph: nx.Graph, path: Path) -> None:
    nx.write_gml(graph, path)


def write_html(graph: nx.Graph, path: Path) -> None:
    net = Network(directed=False)
    for node, data in graph.nodes(data=True):
        display = data.get("display_label", node)
        net.add_node(node, label=f"{node} ({display})")
    for u, v in graph.edges():
        net.add_edge(u, v)
    net.write_html(str(path), notebook=False, open_browser=False)


def write_pdf(graph: nx.Graph, path: Path, *, layout_seed: int = 0) -> None:
    positions = nx.spring_layout(graph, seed=layout_seed)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for u, v in graph.edges():
        edge_x += [positions[u][0], positions[v][0], None]
        edge_y += [positions[u][1], positions[v][1], None]

    nodes = list(graph.nodes())
    node_x = [positions[n][0] for n in nodes]
    node_y = [positions[n][1] for n in nodes]
    labels = [f"{n} ({graph.nodes[n].get('display_label', n)})" for n in nodes]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=edge_x, y=edge_y, mode="lines", line={"width": 1, "color": "gray"}, hoverinfo="none"
        )
    )
    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=labels,
            textposition="top center",
            marker={"size": 18, "color": "steelblue"},
        )
    )
    figure.update_layout(
        showlegend=False,
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
    )
    figure.write_image(str(path), format="pdf")


def render_all(graph: nx.Graph, output_dir: Path, basename: str) -> tuple[Path, Path, Path]:
    """Write GML, PDF, and HTML for ``graph`` under ``output_dir/{basename}.*``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gml_path = output_dir / f"{basename}.gml"
    pdf_path = output_dir / f"{basename}.pdf"
    html_path = output_dir / f"{basename}.html"
    write_gml(graph, gml_path)
    write_pdf(graph, pdf_path)
    write_html(graph, html_path)
    return gml_path, pdf_path, html_path
