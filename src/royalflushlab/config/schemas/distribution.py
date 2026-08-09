"""Data-distribution schema: how agent partitions are drawn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from royalflushlab.config.schemas._util import (
    check_keys,
    require_mapping,
    require_positive_number,
    require_str,
)

_DISTRIBUTION_FIELDS: dict[str, set[str]] = {
    "iid": set(),
    "dirichlet": {"alpha"},
}


@dataclass(frozen=True)
class DataDistributionConfig:
    name: str
    alpha: float | None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.alpha is not None:
            d["alpha"] = self.alpha
        return d

    @classmethod
    def from_dict(cls, raw: Any, *, context: str = "data_distribution") -> DataDistributionConfig:
        mapping = require_mapping(raw, context=context)
        name = require_str(mapping.get("name"), name="name", context=context)
        if name not in _DISTRIBUTION_FIELDS:
            from royalflushlab.config.errors import ConfigValidationError

            raise ConfigValidationError(
                f"{context}.name '{name}' must be one of {sorted(_DISTRIBUTION_FIELDS)}."
            )
        extra_fields = _DISTRIBUTION_FIELDS[name]
        allowed = {"name"} | extra_fields
        check_keys(mapping, allowed=allowed, required=allowed, context=context)

        alpha: float | None = None
        if name == "dirichlet":
            alpha = require_positive_number(mapping["alpha"], name="alpha", context=context)
        return cls(name=name, alpha=alpha)
