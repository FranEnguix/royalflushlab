from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from royalflushlab.analysis import paired


@pytest.mark.parametrize("p_holm", [0.01, 1.0])
def test_every_pair_is_named_on_the_axis_whether_significant_or_not(
    tmp_path: Path, p_holm: float
) -> None:
    comparison = paired.PairedComparison(
        reference="col",
        other="acol",
        n_seeds=3,
        mean_difference=0.1,
        ci_low=0.05,
        ci_high=0.15,
        rank_biserial=1.0,
        wins=3,
        ties=0,
        losses=0,
        p_value=p_holm,
        p_holm=p_holm,
    )
    with patch.object(paired, "_write_figure") as write:
        paired.plot_paired_differences(
            [comparison],
            metric_name="f1_macro",
            measure="at_budget",
            output_path=tmp_path / "plot.png",
        )

    figure = write.call_args.args[0]

    # Plotly guesses a numeric axis when the first series is empty, which hides every pair.
    assert figure.layout.yaxis.type == "category"
    assert "CoL vs ACoL" in {label for trace in figure.data for label in trace.y}
