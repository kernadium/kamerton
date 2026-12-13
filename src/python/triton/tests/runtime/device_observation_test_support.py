"""The capabilities verb's executed device predicate, reused as the device guard of GPU tests.

A GPU test runs only where the capabilities verb would observe its target: the route device is
selected and the runtime exposes its target identity token (``select_route_device_anchor`` and
``observe_capability_runtime_device``, as ``Triton/runner/capabilities/ordinary_capabilities.py``
calls them). A ``RuntimeError`` there is the capabilities refusal (``target_identity_observed``
false); the test then skips as ``environment_unavailable`` naming what was not observed, never
fails. Any other exception class is an engine fault and propagates.
"""

from __future__ import annotations

import pytest

from kamerton_triton._internal.capability_runtime import (
    observe_capability_runtime_device,
    select_route_device_anchor,
)

ENVIRONMENT_UNAVAILABLE = "environment_unavailable"


def observed_target_identity() -> str | None:
    """Return the target identity the capabilities verb observes, or None when it refuses."""

    try:
        anchor = select_route_device_anchor()
        return observe_capability_runtime_device(anchor).target_identity_value
    except RuntimeError:
        return None


def require_observed_device() -> str:
    """Return the observed target identity, or skip as environment_unavailable."""

    target = observed_target_identity()
    if target is None:
        pytest.skip(
            f"{ENVIRONMENT_UNAVAILABLE}: no executable ROCm device was observed "
            "(the capabilities predicate target_identity_observed is false on this host)"
        )
    return target


def require_named_target(named_target_id: str) -> str:
    """Return the observed target when it is the named one, or skip naming both targets."""

    target = require_observed_device()
    if target != named_target_id:
        pytest.skip(
            f"{ENVIRONMENT_UNAVAILABLE}: the observed target {target} has no measurement; "
            f"the registered named target is {named_target_id}"
        )
    return target


__all__ = [
    "ENVIRONMENT_UNAVAILABLE",
    "observed_target_identity",
    "require_named_target",
    "require_observed_device",
]
