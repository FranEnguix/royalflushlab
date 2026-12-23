from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import plotly.graph_objects as go
import pytest


@pytest.fixture
def figures() -> Iterator[list[go.Figure]]:
    """Figures passed to ``write_image``, which is replaced to skip rendering."""
    captured: list[go.Figure] = []

    def fake_write_image(self: go.Figure, path: str) -> None:
        captured.append(self)
        Path(path).write_bytes(b"")

    with patch("plotly.graph_objects.Figure.write_image", fake_write_image):
        yield captured
