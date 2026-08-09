from __future__ import annotations

import pytest

from royalflushlab.topology.naming import (
    display_label,
    display_label_for_id,
    index_of,
    internal_id,
    subscript_label,
    subscript_label_for_id,
    subscript_label_for_owner,
)


def test_internal_id_format() -> None:
    assert internal_id(1) == "a1"
    assert internal_id(10) == "a10"
    assert internal_id(123) == "a123"


def test_internal_id_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        internal_id(0)


def test_display_label_single_digit_no_braces() -> None:
    assert display_label(1) == "$a_1$"
    assert display_label(9) == "$a_9$"


def test_display_label_multi_digit_uses_braces() -> None:
    assert display_label(10) == "$a_{10}$"
    assert display_label(123) == "$a_{123}$"


def test_index_of_round_trips_with_internal_id() -> None:
    for i in (1, 9, 10, 42, 100):
        assert index_of(internal_id(i)) == i


def test_index_of_rejects_non_canonical() -> None:
    with pytest.raises(ValueError):
        index_of("agent1")
    with pytest.raises(ValueError):
        index_of("a")
    with pytest.raises(ValueError):
        index_of("a0x")


def test_display_label_for_id() -> None:
    assert display_label_for_id("a1") == "$a_1$"
    assert display_label_for_id("a10") == "$a_{10}$"


def test_subscript_label_uses_unicode_subscript_digits() -> None:
    assert subscript_label(1) == "a₁"
    assert subscript_label(9) == "a₉"
    assert subscript_label(10) == "a₁₀"
    assert subscript_label(123) == "a₁₂₃"


def test_subscript_label_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        subscript_label(0)


def test_subscript_label_for_id() -> None:
    assert subscript_label_for_id("a1") == "a₁"
    assert subscript_label_for_id("a10") == "a₁₀"


def test_subscript_label_for_owner_handles_agents_and_special_owners() -> None:
    assert subscript_label_for_owner("a1") == "a₁"
    assert subscript_label_for_owner("a10") == "a₁₀"
    assert subscript_label_for_owner("server") == "Server"
    assert subscript_label_for_owner("centralized") == "Centralized"
