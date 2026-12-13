"""Helper processes of the GPU authority tests never outlive the test that started them."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    STARTED_HELPERS,
    end_started_helpers,
)


@pytest.fixture(autouse=True)
def helper_processes_end_with_their_test() -> Iterator[None]:
    """End and reap every helper the test started, and fail the test if one was still running."""
    STARTED_HELPERS.clear()
    yield
    leftover = end_started_helpers()
    STARTED_HELPERS.clear()
    assert not leftover, f"{leftover} helper process(es) outlived the test that started them"
