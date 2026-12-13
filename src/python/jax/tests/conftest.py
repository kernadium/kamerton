"""Every test starts and ends with no execution route selected, as a fresh one-request process."""

from collections.abc import Iterator

import pytest

from kamerton_jax._internal import execution_device

# The kernel tests' shared checks fail with the values compared, like an assert in a test module.
pytest.register_assert_rewrite("kernels.kernel_test_support")


@pytest.fixture(autouse=True)
def unselected_execution_route() -> Iterator[None]:
    """Clear the process's route selection around each test; engine operations select again."""
    execution_device._SELECTION.current = None
    yield
    execution_device._SELECTION.current = None
