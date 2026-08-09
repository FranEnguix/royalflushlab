"""Canonical internal agent identifiers and their display labels.

This is the single canonical utility for converting internal identifiers
(``a1``, ``a2``, ..., ``a10``, ...) into display identifiers
(``$a_1$``, ``$a_2$``, ..., ``$a_{10}$``, ...); no other module may
implement its own formatting convention.
"""

from __future__ import annotations

import re

_INTERNAL_ID_PATTERN = re.compile(r"^a(\d+)$")


def internal_id(index: int) -> str:
    """Return the canonical internal identifier for 1-based ``index``."""
    if index < 1:
        raise ValueError("index must be >= 1.")
    return f"a{index}"


def index_of(agent_id: str) -> int:
    """Return the 1-based index encoded by a canonical internal identifier."""
    match = _INTERNAL_ID_PATTERN.match(agent_id)
    if match is None:
        raise ValueError(f"'{agent_id}' is not a canonical internal agent identifier.")
    return int(match.group(1))


def display_label(index: int) -> str:
    """Return the display label for 1-based ``index``: ``$a_1$``, ``$a_{10}$``, ..."""
    if index < 1:
        raise ValueError("index must be >= 1.")
    if index < 10:
        return f"$a_{index}$"
    return f"$a_{{{index}}}$"


def display_label_for_id(agent_id: str) -> str:
    """Return the display label for a canonical internal identifier."""
    return display_label(index_of(agent_id))


_SUBSCRIPT_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def subscript_label(index: int) -> str:
    """Return ``a`` followed by ``index`` rendered as Unicode subscript digits
    (``a₁``, ``a₁₀``, ...). Unlike :func:`display_label`'s LaTeX ``$a_1$``
    form (meant to stand alone, e.g. a GML/pyvis node label), this renders
    correctly as plain text even when embedded inside a larger string (a
    plot legend/title mixing an algorithm name, agent id, and seed number)
    -- plotly/kaleido only reliably renders embedded LaTeX when the ``$...$``
    span is the entire string, not a fragment of one."""
    if index < 1:
        raise ValueError("index must be >= 1.")
    return f"a{str(index).translate(_SUBSCRIPT_DIGITS)}"


def subscript_label_for_id(agent_id: str) -> str:
    """Return the Unicode-subscript display label for a canonical internal
    agent identifier."""
    return subscript_label(index_of(agent_id))


def subscript_label_for_owner(owner_id: str) -> str:
    """Like :func:`subscript_label_for_id`, but also accepts the non-agent
    model owners (``server``, ``centralized``) used by fedavg/fedprox and
    centralized, returning them capitalized instead."""
    try:
        return subscript_label_for_id(owner_id)
    except ValueError:
        return owner_id.capitalize()
