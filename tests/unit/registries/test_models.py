from __future__ import annotations

import pytest

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.registries.models import get_model_info


def test_mlp_identifier_parses_hidden_sizes() -> None:
    info = get_model_info("mlp64_32")
    assert info.family == "mlp"
    assert info.hidden_sizes == (64, 32)


def test_mlp_identifier_single_layer() -> None:
    info = get_model_info("mlp128")
    assert info.hidden_sizes == (128,)


def test_cnn_small_registered() -> None:
    info = get_model_info("cnn_small")
    assert info.family == "cnn"


def test_mobilenet_registered() -> None:
    info = get_model_info("mobilenet_v3_small")
    assert info.family == "mobilenet"


def test_unknown_model_identifier_raises() -> None:
    with pytest.raises(ConfigValidationError):
        get_model_info("not_a_model")


def test_mlp_identifier_zero_hidden_size_raises() -> None:
    with pytest.raises(ConfigValidationError):
        get_model_info("mlp0_32")
