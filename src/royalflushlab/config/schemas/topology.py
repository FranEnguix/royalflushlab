"""Topology schema: generated or custom communication graph definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas._util import (
    check_keys,
    require_choice,
    require_mapping,
    require_positive_int,
    require_str,
    require_unit_interval,
)

_GENERATED_NAMES = {"complete", "ring", "small_world"}
_SEED_POLICIES = {"fixed", "per_run"}


@dataclass(frozen=True)
class TopologyConfig:
    source: str  # "generated" or "custom"
    seed_policy: str | None
    name: str | None
    k: int | None
    p: float | None
    seed: int | None
    path: str | None

    def to_dict(self) -> dict[str, Any]:
        if self.source == "custom":
            return {"source": "custom", "seed_policy": self.seed_policy, "path": self.path}
        d: dict[str, Any] = {
            "source": "generated",
            "seed_policy": self.seed_policy,
            "name": self.name,
        }
        if self.name == "small_world":
            d["k"] = self.k
            d["p"] = self.p
        if self.seed is not None:
            d["seed"] = self.seed
        return d

    @classmethod
    def from_dict(cls, raw: Any, *, context: str = "topology") -> TopologyConfig:
        mapping = require_mapping(raw, context=context)
        source = require_choice(
            mapping.get("source"), name="source", context=context, choices={"generated", "custom"}
        )
        if source == "custom":
            check_keys(
                mapping,
                allowed={"source", "seed_policy", "path"},
                required={"source", "seed_policy", "path"},
                context=context,
            )
            seed_policy = require_choice(
                mapping["seed_policy"], name="seed_policy", context=context, choices={"fixed"}
            )
            path_str = require_str(mapping["path"], name="path", context=context)
            if not Path(path_str).exists():
                raise ConfigValidationError(
                    f"{context}.path '{path_str}' does not exist. Custom topology files are "
                    "validated but never copied or embedded, so the path must exist at "
                    "expansion time."
                )
            return cls(
                source="custom",
                seed_policy=seed_policy,
                name=None,
                k=None,
                p=None,
                seed=None,
                path=path_str,
            )

        allowed = {"source", "seed_policy", "name", "k", "p", "seed"}
        required = {"source", "seed_policy", "name"}
        check_keys(mapping, allowed=allowed, required=required, context=context)
        seed_policy = require_choice(
            mapping["seed_policy"], name="seed_policy", context=context, choices=_SEED_POLICIES
        )
        name = require_choice(
            mapping["name"], name="name", context=context, choices=_GENERATED_NAMES
        )

        seed = mapping.get("seed")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise ConfigValidationError(f"{context}.seed must be an integer.")

        k: int | None = None
        p: float | None = None
        if name == "small_world":
            if "k" not in mapping or "p" not in mapping:
                raise ConfigValidationError(
                    f"{context}: small_world topology requires 'k' and 'p'."
                )
            if seed is None:
                raise ConfigValidationError(
                    f"{context}: small_world topology requires a 'seed' (randomized rewiring)."
                )
            k = require_positive_int(mapping["k"], name="k", context=context)
            if k % 2 != 0:
                raise ConfigValidationError(f"{context}.k must be even for small_world topology.")
            p = require_unit_interval(mapping["p"], name="p", context=context)
        else:
            if "k" in mapping or "p" in mapping:
                raise ConfigValidationError(
                    f"{context}: 'k' and 'p' are only valid for small_world topology."
                )

        return cls(
            source="generated",
            seed_policy=seed_policy,
            name=name,
            k=k,
            p=p,
            seed=seed,
            path=None,
        )

    def validate_num_agents(
        self, num_agents: int, *, context: str = "topology", strict: bool = True
    ) -> None:
        """Structural checks always apply (a topology that cannot even be
        built is invalid regardless of when it is loaded). ``strict=True``
        (the default) additionally rejects a ``small_world`` configuration
        that is a research-design mistake -- one that produces a complete
        graph before any rewiring -- and is meant for prospective experiment
        creation (``rfl expand``/``run``/``start``). Retrospective analysis
        of already-completed experiments (``rfl analyze``) passes
        ``strict=False``: a historical run's topology choice cannot be
        un-made by re-validating it after the fact, and analysis must still
        be able to load and describe what actually happened."""
        if num_agents < 2:
            raise ConfigValidationError(
                f"{context}: a topology-dependent algorithm requires at least 2 agents."
            )
        if self.source == "custom":
            return
        if self.name == "small_world":
            assert self.k is not None
            if self.k >= num_agents:
                raise ConfigValidationError(
                    f"{context}: small_world 'k' ({self.k}) must be less than num_agents "
                    f"({num_agents})."
                )
            # The Watts-Strogatz ring-lattice base (before any rewiring) is
            # already a complete graph once each node's k/2-per-side reach
            # covers every other node -- true whenever k >= 2*(n//2). This
            # holds regardless of 'p' or 'seed' (rewiring an already-complete
            # graph cannot add edges that do not already exist), so it would
            # silently defeat any comparison against a genuinely sparser
            # topology (e.g. the same study's 'complete' setting).
            if strict and self.k >= 2 * (num_agents // 2):
                raise ConfigValidationError(
                    f"{context}: small_world with k={self.k} and num_agents={num_agents} "
                    "produces a ring lattice that is already a complete graph before any "
                    "rewiring, for any 'p' or 'seed' -- this defeats the purpose of comparing "
                    "against a sparser topology. Reduce 'k' or increase num_agents."
                )
        if self.name == "ring" and num_agents < 3:
            raise ConfigValidationError(f"{context}: ring topology requires at least 3 agents.")
