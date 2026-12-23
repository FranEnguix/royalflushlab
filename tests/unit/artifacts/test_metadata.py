from __future__ import annotations

from unittest.mock import patch

import torch

from royalflushlab.artifacts.metadata import collect_metadata_rows


def test_metadata_names_the_device_that_auto_chose() -> None:
    with patch("royalflushlab.artifacts.metadata.resolve_device", return_value=torch.device("mps")):
        rows = collect_metadata_rows(device_policy="auto", resource_sampling_policy="p")
    values = {(row["scope"], row["key"]): row["value_json"] for row in rows}
    assert values["runtime", "device"] == '"mps"'
    assert values["carbon_tracking", "device_policy"] == '"auto"'
