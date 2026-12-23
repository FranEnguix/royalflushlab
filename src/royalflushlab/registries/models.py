"""Model registry: model-family metadata and identifier parsing.

Only the families and identifiers needed to cover every documented dataset
family are registered (design_decisions.md, item 6):

- ``mlp{h1}_{h2}_...``: a parametrized MLP whose hidden-layer sizes are
  parsed directly from the identifier. Valid for every dataset kind.
- ``cnn_small``: a small two-conv-block CNN. Valid only for image datasets.
- ``mobilenet_v3_small``: ``torchvision.models.mobilenet_v3_small`` with
  randomly initialized (not pretrained) weights, so that model
  initialization stays deterministic from the run seed. Valid only for
  image datasets.
- ``resnet8_gn``: an 8-layer residual network with group normalization. Valid
  only for image datasets. It keeps no running statistics, so nothing but
  trained weights is averaged between agents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from royalflushlab.config.errors import ConfigValidationError

_MLP_PATTERN = re.compile(r"^mlp(\d+(?:_\d+)*)$")


@dataclass(frozen=True)
class ModelInfo:
    """Static metadata about one registered model identifier."""

    key: str
    family: str  # "mlp", "cnn", "mobilenet", "resnet"
    hidden_sizes: tuple[int, ...]
    """Populated only for the "mlp" family; empty otherwise."""


_FIXED_MODEL_REGISTRY: dict[str, ModelInfo] = {
    "cnn_small": ModelInfo(key="cnn_small", family="cnn", hidden_sizes=()),
    "mobilenet_v3_small": ModelInfo(key="mobilenet_v3_small", family="mobilenet", hidden_sizes=()),
    "resnet8_gn": ModelInfo(key="resnet8_gn", family="resnet", hidden_sizes=()),
}


def get_model_info(key: str) -> ModelInfo:
    """Resolve a model identifier to its :class:`ModelInfo`.

    Raises:
        ConfigValidationError: if ``key`` is not a recognized fixed model
            identifier and does not match the ``mlp{h1}_{h2}_...`` pattern.
    """
    if key in _FIXED_MODEL_REGISTRY:
        return _FIXED_MODEL_REGISTRY[key]

    match = _MLP_PATTERN.match(key)
    if match is None:
        raise ConfigValidationError(
            f"Unknown model identifier '{key}'. Expected one of "
            f"{sorted(_FIXED_MODEL_REGISTRY)} or an 'mlp{{h1}}_{{h2}}_...' identifier "
            "such as 'mlp64_32'."
        )
    hidden_sizes = tuple(int(part) for part in match.group(1).split("_"))
    if any(size <= 0 for size in hidden_sizes):
        raise ConfigValidationError(
            f"Invalid model identifier '{key}': all hidden-layer sizes must be positive."
        )
    return ModelInfo(key=key, family="mlp", hidden_sizes=hidden_sizes)
