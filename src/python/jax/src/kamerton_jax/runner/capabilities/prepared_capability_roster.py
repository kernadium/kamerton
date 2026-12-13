"""Complete source-route roster projection, never operative route registration."""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

from kamerton_canonical.runner.protocol.protocol_records import (
    expand_authenticated_selftest_inventory,
)
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.training.residency import project_training_state_residency

from ..._internal.execution_device import JAX_ROUTES
from ..selftest.selftest_fixtures import load_build_selftest_fixtures

# This is the finite existing source admission denominator, not an installed
# engine/layout profile list or a promise of numerical/device qualification.
# One engine roster spans both routes (GPU first, then CPU): the single
# jax_grad configuration times two precisions on each route's own device.
PREPARED_EXECUTION_ROUTES = tuple(
    RequestedExecution(
        engine_id=engine,
        backend_id=backend,
        provider_id=provider,
        target_id=target,
        device_id=device,
        configuration_id="jax_grad",
        master_dtype="fp32",
        compute_dtype=dtype,
        accumulation_dtype="fp32",
        storage_dtype=dtype,
        materialization_permission="none",
    )
    for engine, backend, provider, target, device in JAX_ROUTES
    for dtype in ("bf16", "fp32")
)


@dataclass(frozen=True, slots=True)
class PreparedCapabilityRoster:
    """Full retained twelve-row bytes for all four source routes, not six selected rows."""

    canonical_bytes: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes).hexdigest()


def prepare_build_capability_roster(source_root: Path) -> PreparedCapabilityRoster:
    """Authenticate once and use the designated projection for every source route.

    No request-selected subset, caller fixture or regenerated answer defines
    this denominator. Installation must replace the private provider identity and
    regenerate the roster once; these bytes cannot be transferred to that build.
    This declaration does not execute, pass or calibrate any numerical selftest.
    """
    fixtures = load_build_selftest_fixtures(source_root, PREPARED_EXECUTION_ROUTES[0])
    return PreparedCapabilityRoster(
        expand_authenticated_selftest_inventory(
            fixtures.inventory, tuple(asdict(route) for route in PREPARED_EXECUTION_ROUTES)
        )
    )


def prepared_training_residency_rows() -> tuple[dict[str, object], ...]:
    """Bind the existing resident train loop to every source route in digest order.

    ordinary_training._execute_training loads parameter/state once, advances
    ResidentTrainingState in memory and captures full state after the loop. Its
    scalar loss readback is permitted. This implementation property is not a
    device predicate, calibrated numerical result or physical qualification.
    """
    return tuple(project_training_state_residency(PREPARED_EXECUTION_ROUTES, "implemented"))
