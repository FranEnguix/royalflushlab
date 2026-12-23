"""Energy and CO2 comparison across algorithms, guarded against mixed methods."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from plotly.subplots import make_subplots

from royalflushlab.analysis.aggregate import RunSummary
from royalflushlab.analysis.plots import PANEL_FIGURE_WIDTH, _write_figure
from royalflushlab.analysis.resource_plots import seed_mean_bar

RunsByAlgorithm = dict[str, list[RunSummary]]


def without_incomparable_energy(
    runs_by_algorithm: RunsByAlgorithm,
) -> tuple[RunsByAlgorithm, list[str]]:
    """Drop energy measured in several ways, and CO2 that is based on it or on
    several carbon intensities. Returns the runs and what was dropped."""
    summaries = [s for runs in runs_by_algorithm.values() for s in runs]
    sources = sorted({s.energy_source for s in summaries if s.energy_source is not None})
    intensities = sorted(
        {
            s.carbon_intensity_g_per_kwh
            for s in summaries
            if s.carbon_intensity_g_per_kwh is not None
        }
    )
    if len(sources) > 1:
        message = f"energy and CO2 left out, because energy came from different sources: {sources}"
        return _cleared(runs_by_algorithm, energy=True), [message]
    if len(intensities) > 1:
        message = f"CO2 left out, because runs used different carbon intensities: {intensities}"
        return _cleared(runs_by_algorithm, energy=False), [message]
    return runs_by_algorithm, []


def _cleared(runs_by_algorithm: RunsByAlgorithm, *, energy: bool) -> RunsByAlgorithm:
    return {
        algo_name: [
            replace(s, emissions_mg=None, energy_joules=None if energy else s.energy_joules)
            for s in runs
        ]
        for algo_name, runs in runs_by_algorithm.items()
    }


def plot_energy_and_emissions(runs_by_algorithm: RunsByAlgorithm, *, output_path: Path) -> None:
    """Whole-run energy and CO2, as mean ± SD across seeds.

    One total is recorded per run, not a time series, so unlike the trajectory
    and resource-usage plots this is never scoped to a budget's
    reached-checkpoint: every budget folder shows the same values. A quantity
    that no run recorded has no panel, and nothing is written without energy.
    """
    panels = []
    for title, name, field in (
        ("Energy (J), mean ± SD", "Mean energy (J)", "energy_joules"),
        ("CO2eq (mg), mean ± SD", "Mean CO2eq (mg)", "emissions_mg"),
    ):
        bar = seed_mean_bar(
            name,
            {
                algo_name: [
                    value
                    for s in runs_by_algorithm[algo_name]
                    if (value := getattr(s, field)) is not None
                ]
                for algo_name in sorted(runs_by_algorithm)
            },
        )
        if bar is not None:
            panels.append((title, bar))
    if not panels:
        return

    figure = make_subplots(rows=1, cols=len(panels), subplot_titles=[title for title, _ in panels])
    for col, (_, bar) in enumerate(panels, start=1):
        figure.add_trace(bar, row=1, col=col)
    figure.update_layout(
        title="Whole-run energy and carbon-equivalent emissions",
        template="plotly_white",
        width=PANEL_FIGURE_WIDTH,
        showlegend=False,
    )
    figure.update_xaxes(dtick=1)
    _write_figure(figure, output_path)
