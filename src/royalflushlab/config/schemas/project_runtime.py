"""Project and runtime schemas: identity and repeated-run configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from royalflushlab.config.schemas._util import (
    check_keys,
    require_mapping,
    require_positive_int,
    require_positive_number,
    require_str,
)

_PROJECT_ALLOWED = {"name", "description"}
_RUNTIME_REQUIRED = {"device", "base_seed", "runs"}
_RUNTIME_ALLOWED = _RUNTIME_REQUIRED | {"carbon_intensity_g_per_kwh"}
SWISS_CARBON_INTENSITY_G_PER_KWH = 90.0
"""Default: Swiss consumer mix of 2025, with imported electricity. Source: VSE,
"CO2-Gehalt des Strommix Schweiz bis 2050", 25 February 2026."""
_DEVICES = {"auto", "cpu", "cuda", "mps"}


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description}

    @classmethod
    def from_dict(cls, raw: Any, *, context: str = "project") -> ProjectConfig:
        mapping = require_mapping(raw, context=context)
        check_keys(mapping, allowed=_PROJECT_ALLOWED, required=_PROJECT_ALLOWED, context=context)
        return cls(
            name=require_str(mapping["name"], name="name", context=context),
            description=require_str(mapping["description"], name="description", context=context),
        )


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    base_seed: int
    runs: int
    carbon_intensity_g_per_kwh: float = SWISS_CARBON_INTENSITY_G_PER_KWH
    """Grams of CO2-equivalent per kWh of electricity."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "base_seed": self.base_seed,
            "runs": self.runs,
            "carbon_intensity_g_per_kwh": self.carbon_intensity_g_per_kwh,
        }

    @classmethod
    def from_dict(cls, raw: Any, *, context: str = "runtime") -> RuntimeConfig:
        mapping = require_mapping(raw, context=context)
        check_keys(mapping, allowed=_RUNTIME_ALLOWED, required=_RUNTIME_REQUIRED, context=context)
        device = mapping["device"]
        if device not in _DEVICES:
            from royalflushlab.config.errors import ConfigValidationError

            raise ConfigValidationError(f"{context}.device must be one of {sorted(_DEVICES)}.")
        base_seed = mapping["base_seed"]
        if not isinstance(base_seed, int) or isinstance(base_seed, bool):
            from royalflushlab.config.errors import ConfigValidationError

            raise ConfigValidationError(f"{context}.base_seed must be an integer.")
        return cls(
            device=device,
            base_seed=base_seed,
            runs=require_positive_int(mapping["runs"], name="runs", context=context),
            carbon_intensity_g_per_kwh=require_positive_number(
                mapping.get("carbon_intensity_g_per_kwh", SWISS_CARBON_INTENSITY_G_PER_KWH),
                name="carbon_intensity_g_per_kwh",
                context=context,
            ),
        )

    def seeds(self) -> list[int]:
        """Deterministic run seeds: ``base_seed, base_seed + 1, ..., base_seed + runs - 1``."""
        return [self.base_seed + i for i in range(self.runs)]
