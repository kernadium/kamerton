"""The pinned IREE runtime is admitted once per process; a refusal is never remembered."""

from collections.abc import Callable
from importlib.metadata import version
from unittest.mock import patch

import pytest

from kamerton_iree._internal.iree_hal_api import staging_read_runtime_api
from kamerton_iree._internal.iree_runtime_api import (
    kernel_runtime_api,
    metadata_runtime_api,
    runtime_api,
)

_OWNER = "kamerton_iree._internal.iree_runtime_api"


@pytest.mark.parametrize(
    "borrow",
    [
        pytest.param(runtime_api, id="array-api"),
        pytest.param(kernel_runtime_api, id="kernel-api"),
        pytest.param(metadata_runtime_api, id="metadata-api"),
        pytest.param(staging_read_runtime_api, id="staging-read-api"),
    ],
)
def test_should_read_the_installed_version_once_when_the_runtime_is_borrowed_repeatedly(
    borrow: Callable[[], object],
) -> None:
    # Given: a fresh process admission and a counted read of the installed runtime version.
    with patch(_OWNER + ".version", wraps=version) as read_version:
        # When: the same runtime boundary is borrowed three times.
        borrowed = [borrow() for _ in range(3)]

    # Then: the version is read from disk once and every borrow returns the same admission.
    assert read_version.call_count == 1
    assert all(item is borrowed[0] for item in borrowed)


def test_should_refuse_every_borrow_when_the_installed_runtime_is_not_the_pinned_one() -> None:
    # Given: an installed runtime version that differs from the pin.
    with patch(_OWNER + ".version", return_value="unselected") as read_version:
        # When: the runtime is borrowed twice.
        for _ in range(2):
            with pytest.raises(RuntimeError, match="exact version"):
                runtime_api()

    # Then: the refusal was not remembered as an admission; each borrow checked again.
    assert read_version.call_count == 2
