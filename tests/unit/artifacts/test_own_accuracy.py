from __future__ import annotations

import numpy as np
import pytest

from royalflushlab.artifacts.own_accuracy import (
    build_own_accuracy_rows,
    label_shares,
    own_accuracy,
)
from royalflushlab.data.partition import AgentSplit

# Accuracy 0.8 on class 0 and 0.5 on class 1.
MATRIX = np.array([[8, 2], [5, 5]])


def test_own_accuracy_weights_each_class_by_the_agents_share_of_it() -> None:
    assert own_accuracy(MATRIX, np.array([1.0, 0.0])) == pytest.approx(0.8)
    assert own_accuracy(MATRIX, np.array([0.25, 0.75])) == pytest.approx(0.575)


def test_own_accuracy_leaves_out_classes_without_test_examples() -> None:
    matrix = np.array([[8, 2, 0], [5, 5, 0], [0, 0, 0]])
    assert own_accuracy(matrix, np.array([0.5, 0.0, 0.5])) == pytest.approx(0.8)
    with pytest.raises(ValueError, match="no example"):
        own_accuracy(matrix, np.array([0.0, 0.0, 1.0]))


def test_label_shares_use_only_each_agents_training_data() -> None:
    labels = np.array([0, 0, 1, 1, 1])
    splits = [
        AgentSplit(agent_id="a1", train_indices=np.array([0, 2]), validation_indices=np.array([1])),
        AgentSplit(agent_id="a2", train_indices=np.array([3, 4]), validation_indices=np.array([])),
    ]
    shares = label_shares(splits, labels, [0, 1])
    assert shares["a1"].tolist() == [0.5, 0.5]
    assert shares["a2"].tolist() == [0.0, 1.0]


@pytest.mark.parametrize(("owner", "agents"), [("a2", ["a2"]), ("server", ["a1", "a2"])])
def test_a_shared_model_is_scored_for_every_agent(owner: str, agents: list[str]) -> None:
    rows = build_own_accuracy_rows(
        run_id="r",
        checkpoint_id="e1",
        model_owner_id=owner,
        confusion_matrix=MATRIX,
        shares_by_agent={"a1": np.array([1.0, 0.0]), "a2": np.array([0.0, 1.0])},
    )
    assert [row["agent_id"] for row in rows] == agents
