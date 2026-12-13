"""Shared matrix fixtures for checker-registry and CLI coverage tests."""

from __future__ import annotations

from typing import cast

import pytest


@pytest.fixture(
    params=(
        pytest.param((), id="cpp"),
        pytest.param(("rust_cubecl",), id="cubecl"),
        pytest.param(("rust_burn", "rust_cubecl"), id="burn-cubecl"),
    ),
)
def native_cut(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """One literal-ID native registration cut matrix."""
    return cast(tuple[str, ...], request.param)


@pytest.fixture(
    params=(
        pytest.param(False, id="pre-mojo"),
        pytest.param(True, id="mojo"),
    ),
)
def mojo_active(request: pytest.FixtureRequest) -> bool:
    """One literal-ID Mojo activation toggle."""
    return cast(bool, request.param)
