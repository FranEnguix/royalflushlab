from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def run_seeds_in_process(request: pytest.FixtureRequest) -> Iterator[None]:
    """A child process cannot see the fake datasets these tests patch in, so
    seeds run in the test process unless a test is marked ``real_process``."""
    if request.node.get_closest_marker("real_process"):
        yield
        return

    def call_directly(function: Any, /, *args: Any, **kwargs: Any) -> Any:
        return function(*args, **kwargs)

    with patch("royalflushlab.runner.queue_runner.run_in_new_process", call_directly):
        yield
