from __future__ import annotations

from pathlib import Path

import pytest

from royalflushlab.config.errors import ConfigValidationError
from royalflushlab.config.schemas.topology import TopologyConfig


def test_custom_topology_requires_seed_policy(tmp_path: Path) -> None:
    gml_path = tmp_path / "custom.gml"
    gml_path.write_text("graph [ ]", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="seed_policy"):
        TopologyConfig.from_dict({"source": "custom", "path": str(gml_path)})


def test_custom_topology_rejects_per_run(tmp_path: Path) -> None:
    gml_path = tmp_path / "custom.gml"
    gml_path.write_text("graph [ ]", encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        TopologyConfig.from_dict(
            {"source": "custom", "seed_policy": "per_run", "path": str(gml_path)}
        )


def test_custom_topology_accepts_fixed_and_round_trips(tmp_path: Path) -> None:
    gml_path = tmp_path / "custom.gml"
    gml_path.write_text("graph [ ]", encoding="utf-8")
    config = TopologyConfig.from_dict(
        {"source": "custom", "seed_policy": "fixed", "path": str(gml_path)}
    )
    assert config.seed_policy == "fixed"
    assert config.to_dict() == {
        "source": "custom",
        "seed_policy": "fixed",
        "path": str(gml_path),
    }


def test_generated_topology_still_accepts_both_seed_policies() -> None:
    for policy in ("fixed", "per_run"):
        config = TopologyConfig.from_dict(
            {"source": "generated", "seed_policy": policy, "name": "ring"}
        )
        assert config.seed_policy == policy


def test_small_world_rejects_k_that_produces_a_complete_ring_lattice() -> None:
    # n=5, k=4: each node's k/2=2-per-side reach already covers all 4 other
    # nodes before any rewiring, for any p/seed -- a real user-discovered
    # case (small_world__n005__seed2026__k4__p0.2.gml was, in fact, K5).
    config = TopologyConfig.from_dict(
        {
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": 4,
            "p": 0.2,
            "seed": 1,
        }
    )
    with pytest.raises(ConfigValidationError, match="complete graph"):
        config.validate_num_agents(5)


def test_small_world_accepts_k_below_the_complete_threshold() -> None:
    # n=10, k=4: 2*(10//2)=10 > 4, genuinely sparser than complete.
    config = TopologyConfig.from_dict(
        {
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": 4,
            "p": 0.2,
            "seed": 1,
        }
    )
    config.validate_num_agents(10)  # must not raise


def test_small_world_boundary_case_is_rejected() -> None:
    # n=7, k=6: the complete-lattice threshold is 2*(7//2)=6, and k=6 meets
    # it exactly (>=), so this must be rejected even though k < num_agents
    # (6 < 7) passes the separate, weaker pre-existing check.
    config = TopologyConfig.from_dict(
        {
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": 6,
            "p": 0.1,
            "seed": 1,
        }
    )
    with pytest.raises(ConfigValidationError, match="complete graph"):
        config.validate_num_agents(7)


def test_small_world_complete_graph_check_is_skipped_when_not_strict() -> None:
    # rfl analyze (retrospective) must still be able to load a historical
    # experiment whose small_world config would fail the prospective-only
    # check applied by rfl expand/run/start.
    config = TopologyConfig.from_dict(
        {
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": 4,
            "p": 0.2,
            "seed": 1,
        }
    )
    config.validate_num_agents(5, strict=False)  # must not raise


def test_small_world_structural_checks_still_apply_when_not_strict() -> None:
    # strict=False only waives the "research design smell" check; a
    # topology that cannot even be built (k >= num_agents) is still invalid
    # no matter who is loading it.
    config = TopologyConfig.from_dict(
        {
            "source": "generated",
            "seed_policy": "fixed",
            "name": "small_world",
            "k": 6,
            "p": 0.2,
            "seed": 1,
        }
    )
    with pytest.raises(ConfigValidationError, match="must be less than num_agents"):
        config.validate_num_agents(5, strict=False)
