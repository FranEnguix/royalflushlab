"""Algorithm schema: a resolved algorithm identifier plus its parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.registries.algorithms import get_algorithm_info


@dataclass(frozen=True)
class AlgorithmConfig:
    name: str
    params: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name}
        if self.params:
            d["params"] = dict(self.params)
        return d

    @classmethod
    def from_normalized(cls, raw: Any, *, context: str = "algorithm") -> AlgorithmConfig:
        """Parse one already-expanded grid ``algorithm`` list item.

        Accepts either a bare string (``local``) or a mapping with ``name``
        and an optional ``params`` mapping (``{name: fedprox, params: {mu: 0.1}}``).
        """
        if isinstance(raw, str):
            name, params = raw, {}
        elif isinstance(raw, dict):
            extra = set(raw) - {"name", "params"}
            if extra:
                raise ConfigValidationError(
                    f"{context} has unknown field(s) {sorted(extra)}; allowed fields are "
                    "['name', 'params']."
                )
            if "name" not in raw:
                raise ConfigValidationError(f"{context} is missing required field 'name'.")
            name = raw["name"]
            params = raw.get("params", {})
            if not isinstance(params, dict):
                raise ConfigValidationError(f"{context}.params must be a mapping.")
        else:
            raise ConfigValidationError(
                f"{context} must be a string or a mapping, got {type(raw).__name__}."
            )

        if not isinstance(name, str) or not name:
            raise ConfigValidationError(f"{context}.name must be a non-empty string.")

        info = get_algorithm_info(name)  # raises ConfigValidationError if unknown
        info.validate_params(params)
        return cls(name=name, params=dict(params))
