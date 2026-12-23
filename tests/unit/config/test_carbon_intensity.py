from __future__ import annotations

from importlib import resources
from typing import Any

import pytest
import yaml

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas.project_runtime import (
    SWISS_CARBON_INTENSITY_G_PER_KWH,
    RuntimeConfig,
)

BASE = {"device": "cpu", "base_seed": 1, "runs": 2}


def test_switzerland_is_the_default_and_is_written_to_the_experiment() -> None:
    config = RuntimeConfig.from_dict(BASE)
    assert config.carbon_intensity_g_per_kwh == 90
    assert config.to_dict() == {**BASE, "carbon_intensity_g_per_kwh": 90}


def test_grid_template_uses_the_default() -> None:
    template = resources.files("royalflushlab.config") / "templates/experiment_grid_template.yml"
    runtime = yaml.safe_load(template.read_text(encoding="utf-8"))["runtime"]
    assert runtime["carbon_intensity_g_per_kwh"] == SWISS_CARBON_INTENSITY_G_PER_KWH


def test_intensity_survives_a_round_trip() -> None:
    config = RuntimeConfig.from_dict({**BASE, "carbon_intensity_g_per_kwh": 153.6})
    assert RuntimeConfig.from_dict(config.to_dict()) == config
    assert config.carbon_intensity_g_per_kwh == 153.6


@pytest.mark.parametrize("value", [0, -1, "458", True, None])
def test_invalid_intensity_is_rejected(value: Any) -> None:
    with pytest.raises(ConfigValidationError, match="carbon_intensity_g_per_kwh"):
        RuntimeConfig.from_dict({**BASE, "carbon_intensity_g_per_kwh": value})
