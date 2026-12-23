from __future__ import annotations

from typing import Any

import pytest

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas.project_runtime import RuntimeConfig

BASE = {"device": "cpu", "base_seed": 1, "runs": 2}


def test_older_grids_without_an_intensity_stay_valid_and_unchanged() -> None:
    config = RuntimeConfig.from_dict(BASE)
    assert config.carbon_intensity_g_per_kwh is None
    assert config.to_dict() == BASE


def test_intensity_survives_a_round_trip() -> None:
    config = RuntimeConfig.from_dict({**BASE, "carbon_intensity_g_per_kwh": 153.6})
    assert RuntimeConfig.from_dict(config.to_dict()) == config
    assert config.carbon_intensity_g_per_kwh == 153.6


@pytest.mark.parametrize("value", [0, -1, "458", True])
def test_invalid_intensity_is_rejected(value: Any) -> None:
    with pytest.raises(ConfigValidationError, match="carbon_intensity_g_per_kwh"):
        RuntimeConfig.from_dict({**BASE, "carbon_intensity_g_per_kwh": value})
