"""Normalized model-space compatibility functions (algorithms.tex, section 4).

All three functions return a value in ``[0, 1]``, using a fixed ``1e-12``
numerical safeguard against near-zero norms/variances (design_decisions.md,
item 8) so the stated range is preserved exactly rather than producing
``nan``/``inf``.
"""

from __future__ import annotations

import torch

_EPS = 1e-12

SIMILARITY_FUNCTIONS: tuple[str, ...] = ("cosine", "pearson", "euclidean")


def cosine_compatibility(u: torch.Tensor, v: torch.Tensor) -> float:
    dot = torch.dot(u, v)
    denom = torch.linalg.norm(u) * torch.linalg.norm(v) + _EPS
    cosine_similarity = (dot / denom).clamp(-1.0, 1.0)
    return float(0.5 * (1.0 + cosine_similarity))


def pearson_compatibility(u: torch.Tensor, v: torch.Tensor) -> float:
    u_centered = u - u.mean()
    v_centered = v - v.mean()
    numerator = torch.dot(u_centered, v_centered)
    denom = torch.linalg.norm(u_centered) * torch.linalg.norm(v_centered) + _EPS
    correlation = (numerator / denom).clamp(-1.0, 1.0)
    return float(0.5 * (1.0 + correlation))


def euclidean_compatibility(u: torch.Tensor, v: torch.Tensor) -> float:
    u_unit = u / (torch.linalg.norm(u) + _EPS)
    v_unit = v / (torch.linalg.norm(v) + _EPS)
    distance = torch.linalg.norm(u_unit - v_unit)
    return float(1.0 - 0.5 * distance)


_FUNCTIONS = {
    "cosine": cosine_compatibility,
    "pearson": pearson_compatibility,
    "euclidean": euclidean_compatibility,
}


def compatibility_score(name: str, u: torch.Tensor, v: torch.Tensor) -> float:
    try:
        fn = _FUNCTIONS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown similarity function '{name}'.") from exc
    return fn(u, v)
