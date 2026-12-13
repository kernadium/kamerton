"""Finite python_triton execution profiles shared by ordinary admission and the declared roster.

These labels preserve the retained python_triton graph, initialization, optimizer, diagnostic and
scenario profiles. Model, optimizer and batch contents remain separate workload records;
the labels do not constrain those records. Both implemented precision routes exist
for each profile. No materializing route exists, so the retained permission is ``forbid``.
"""

from typing import Final

from kamerton_canonical.runner.protocol.request_records import RequestedExecution

from kamerton_triton.engine.capability.capability_identity import (
    CAPABILITY_BACKEND_ID,
    CAPABILITY_DEVICE_ID,
    CAPABILITY_ENGINE_ID,
    CAPABILITY_PROVIDER_ID,
    CAPABILITY_TARGET_ID,
)

from ._ordinary_errors import invalid

REGISTERED_CONFIGURATION_IDS: Final = (
    "diagnostic_q8_test",
    "diagnostic_test",
    "graph_forward_test",
    "initialization_test",
    "optimizer_state_test",
    "scen001_adamw32_mse_biasless_fp32",
)
REGISTERED_MATERIALIZATION_PERMISSIONS: Final = ("forbid",)
REGISTERED_EXECUTION_ROUTES: Final = tuple(
    RequestedExecution(
        engine_id=CAPABILITY_ENGINE_ID,
        backend_id=CAPABILITY_BACKEND_ID,
        provider_id=CAPABILITY_PROVIDER_ID,
        configuration_id=configuration_id,
        target_id=CAPABILITY_TARGET_ID,
        device_id=CAPABILITY_DEVICE_ID,
        master_dtype="fp32",
        compute_dtype=dtype,
        accumulation_dtype="fp32",
        storage_dtype=dtype,
        materialization_permission=permission,
    )
    for configuration_id in REGISTERED_CONFIGURATION_IDS
    for permission in REGISTERED_MATERIALIZATION_PERMISSIONS
    for dtype in ("bf16", "fp32")
)


def require_registered_identifiers(execution: RequestedExecution) -> None:
    """Reject unknown profile/permission identifiers before device work or artifact reads."""

    if execution.configuration_id not in REGISTERED_CONFIGURATION_IDS:
        raise invalid("execution configuration_id is not registered by python_triton")
    if execution.materialization_permission not in REGISTERED_MATERIALIZATION_PERMISSIONS:
        raise invalid("execution materialization_permission is not registered by python_triton")
