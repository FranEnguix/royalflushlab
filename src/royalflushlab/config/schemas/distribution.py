"""Data-distribution schema: how agent partitions are drawn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas._util import (
    check_keys,
    require_mapping,
    require_positive_int,
    require_positive_number,
    require_str,
)

_DISTRIBUTION_FIELDS: dict[str, set[str]] = {
    "iid": set(),
    "dirichlet": {"alpha"},
    "groups": {"num_groups", "majority_share"},
}
MIN_GROUPS = 2


@dataclass(frozen=True)
class DataDistributionConfig:
    name: str
    alpha: float | None
    num_groups: int | None = None
    """``groups`` only: how many groups of agents have a similar label mix."""
    majority_share: float | None = None
    """``groups`` only: the part of each class that goes to the group it belongs to."""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.alpha is not None:
            d["alpha"] = self.alpha
        if self.num_groups is not None:
            d["num_groups"] = self.num_groups
        if self.majority_share is not None:
            d["majority_share"] = self.majority_share
        return d

    @classmethod
    def from_dict(cls, raw: Any, *, context: str = "data_distribution") -> DataDistributionConfig:
        mapping = require_mapping(raw, context=context)
        name = require_str(mapping.get("name"), name="name", context=context)
        if name not in _DISTRIBUTION_FIELDS:
            raise ConfigValidationError(
                f"{context}.name '{name}' must be one of {sorted(_DISTRIBUTION_FIELDS)}."
            )
        extra_fields = _DISTRIBUTION_FIELDS[name]
        allowed = {"name"} | extra_fields
        check_keys(mapping, allowed=allowed, required=allowed, context=context)

        alpha: float | None = None
        if name == "dirichlet":
            alpha = require_positive_number(mapping["alpha"], name="alpha", context=context)
        num_groups: int | None = None
        majority_share: float | None = None
        if name == "groups":
            num_groups = require_positive_int(
                mapping["num_groups"], name="num_groups", context=context
            )
            majority_share = require_positive_number(
                mapping["majority_share"], name="majority_share", context=context
            )
            if num_groups < MIN_GROUPS:
                raise ConfigValidationError(f"{context}.num_groups must be at least {MIN_GROUPS}.")
            if not 1 / num_groups < majority_share <= 1:
                raise ConfigValidationError(
                    f"{context}.majority_share must be above 1/num_groups, which would be IID, "
                    "and at most 1."
                )
        return cls(name=name, alpha=alpha, num_groups=num_groups, majority_share=majority_share)
