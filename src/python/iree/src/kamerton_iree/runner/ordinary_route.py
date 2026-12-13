"""Exact preview route identity; source registration does not qualify device execution."""

import re
from dataclasses import asdict, replace
from importlib.metadata import version

from kamerton_canonical.configuration.records import ExecutionConfiguration
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, RequestedExecution
from kamerton_python_shared.route_selection import route_identity

from ..kernels.execution_target import (
    ENGINE_ID,
    ROUTE_TARGETS,
    IreeExecutionTarget,
    select_execution_target,
    selected_execution_target,
)
from ..kernels.route_evidence import IreeRouteEvidence


class GraphAdmissionError(ValueError):
    """Raised when an ordinary request fails python_iree route admission."""


# Every private route's ordinary requests carry this one fixed developer configuration.
_PRIVATE_CONFIGURATION_ID = "python_iree_test"


def _private_route(target: IreeExecutionTarget) -> dict[str, str]:
    """The fixed fields of the private route that executes on one target."""
    return {
        "engine_id": ENGINE_ID,
        "backend_id": target.backend_id,
        "provider_id": target.provider_id,
        "configuration_id": _PRIVATE_CONFIGURATION_ID,
        "target_id": target.target_id,
        "device_id": target.device_id,
    }


# The engine's route table: each private route's fixed fields and the target it executes on.
# One shared model code runs on both; a route never substitutes the other's target.
PRIVATE_ROUTES: tuple[tuple[dict[str, str], IreeExecutionTarget], ...] = tuple(
    (_private_route(target), target) for target in ROUTE_TARGETS
)
_PRIVATE_ROUTE = PRIVATE_ROUTES[0][0]


def _route_of(execution: RequestedExecution) -> tuple[dict[str, str], IreeExecutionTarget] | None:
    fields = asdict(execution)
    observed = {name: fields[name] for name in _PRIVATE_ROUTE}
    return next((entry for entry in PRIVATE_ROUTES if entry[0] == observed), None)


def resolved_private_execution(request: ParsedRequest) -> RequestedExecution:
    """Name only the selected private implementation, including on failed admission.

    A request naming a private route resolves to it; any other request resolves to the GPU route.
    """
    entry = _route_of(request.requested_execution)
    return replace(request.requested_execution, **(_PRIVATE_ROUTE if entry is None else entry[0]))


def private_route_expectation(request: ParsedRequest) -> ExecutionConfiguration:
    """Select only the existing python_iree developer routes; no caller-controlled promotion."""
    return private_execution_expectation(request.requested_execution)


def private_execution_expectation(execution: RequestedExecution) -> ExecutionConfiguration:
    """Admit the same actual execution DTO for a request or persisted producer report.

    Admitting a route selects its execution target for this one-request process; an execution
    of the other route than the process already selected is refused.
    """
    fields = asdict(execution)
    entry = _route_of(execution)
    if entry is None or fields["materialization_permission"] != "none":
        raise GraphAdmissionError(
            "ordinary request is outside the inactive python_iree source-local route"
        )
    try:
        select_execution_target(entry[1])
    except ValueError as error:
        raise GraphAdmissionError(
            "ordinary request belongs to another route than this process selected"
        ) from error
    # All fixed fields were independently selected above; remaining dtype/mode
    # fields are still admitted by the existing closed graph/profile join.
    return ExecutionConfiguration(**fields)


def select_route_target(execution: RequestedExecution) -> None:
    """Select the target of the private route whose identity a capabilities request names."""
    named = route_identity(execution)
    target = next((target for target in ROUTE_TARGETS if target.route_identity == named), None)
    if target is None:
        raise GraphAdmissionError("capability request is outside the python_iree private routes")
    select_execution_target(target)


def route_flushes_subnormals(
    execution: ExecutionConfiguration | RequestedExecution, *, dtype: str | None = None
) -> bool:
    """Report whether the admitted IREE route declares subnormal flush-to-zero for dtype."""
    named = route_identity(execution)
    target = next((item for item in ROUTE_TARGETS if item.route_identity == named), None)
    if target is None:
        raise ValueError("subnormal flush declaration requires an admitted IREE route")
    return (execution.compute_dtype if dtype is None else dtype) in target.flushes_subnormal_dtypes


def _authenticate_executed_routes(routes: tuple[IreeRouteEvidence, ...]) -> None:
    """Check actual current native records, never retained original producer routes."""
    digest = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
    target = selected_execution_target()
    rocm_version = target.rocm_version()
    if not routes:
        raise RuntimeError("actual graph execution supplied no native route records")
    # Read the installed compiler and runtime metadata once per call, not once per route: a
    # training step authenticates dozens of operator routes, and each read scans sys.path.
    compiler_version = version("iree-base-compiler")
    runtime_version = version("iree-base-runtime")
    for route in routes:
        if (
            type(route) is not IreeRouteEvidence
            or route.compiler_version != compiler_version
            or route.runtime_version != runtime_version
            or route.rocm_version != rocm_version
            or route.compiler_target_device != target.compiler_target_device
            or route.target_architecture != target.target_architecture
            or route.hal_driver != target.hal_driver
            or route.hal_device_id != target.hal_device_id
            or route.hal_devices_enumerated != 1
            or not route.hal_device_name
            or (target.device_path_required and not route.hal_device_path)
            or digest.fullmatch(route.stablehlo_module_sha256) is None
            or digest.fullmatch(route.vmfb_sha256) is None
            or route.layout_materialization_count != 0
        ):
            raise RuntimeError(
                "executed graph route differs from the exact private python_iree runtime"
            )
