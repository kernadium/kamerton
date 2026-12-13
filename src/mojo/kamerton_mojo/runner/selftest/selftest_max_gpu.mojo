"""Private selected MAX route composition, never public route activation.

Common scalar/PRNG/initialization KATs reuse the shared Mojo leaf owners. Both
numerical purposes execute MAX; no CPU numerical route is substituted.
"""

from kamerton_mojo.runner.selftest.selftest import (
    _InternalSelftestResult,
    _execute_internal_selftest_route,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    DispatchRoute,
    RunnerInputPayload,
)
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
    admit_private_max_gpu_selected_execution,
)
from kamerton_mojo.runner.device.visibility_mapping import (
    capture_private_max_gpu_visibility_mapping,
    require_current_private_max_gpu_visibility,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_semantics import (
    _admit_dispatch_semantics,
)
from kamerton_mojo.runner.types import EngineRequest


def execute_private_mapped_max_gpu_selftest(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    repository_root: String,
) raises OperationFailure -> _InternalSelftestResult:
    """Authenticate before enumeration and recheck the map after collection.

    A collected numerical NoEvidence result remains NoEvidence. This is not a
    capability snapshot, roster admission or public report/publication entry.
    """
    var route: DispatchRoute
    try:
        _ = _authenticate_request_identity(request)
        route = _admit_dispatch_semantics(request, inputs)
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())
    if route != DispatchRoute.selftest:
        raise _usage("max_selftest_verb_required")
    var mapping = capture_private_max_gpu_visibility_mapping(request)
    var result = execute_private_selected_max_gpu_selftest(
        request, inputs, repository_root, mapping.selection
    )
    require_current_private_max_gpu_visibility(mapping, request)
    return result^


def execute_private_selected_max_gpu_selftest(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    repository_root: String,
    selected_device: PrivateMaxGpuDeviceSelection,
) raises OperationFailure -> _InternalSelftestResult:
    """Request-bound private execution only; no public wire/result activation."""
    admit_private_max_gpu_selected_execution(
        request.requested_execution(), selected_device
    )
    var route: DispatchRoute
    try:
        _ = _authenticate_request_identity(request)
        route = _admit_dispatch_semantics(request, inputs)
    except _:
        raise _usage("invalid_private_max_selftest_request_or_inputs")
    if route != DispatchRoute.selftest:
        raise _usage("max_selftest_verb_required")
    return execute_internal_max_gpu_selftest(
        repository_root,
        request.requested_execution().compute_dtype(),
        selected_device.native_ordinal,
        selected_device.native_api,
    )


def execute_internal_max_gpu_selftest(
    repository_root: String,
    numeric_mode: String,
    native_ordinal: Int = 0,
    native_api: String = "hip",
) raises OperationFailure -> _InternalSelftestResult:
    var device = PrivateMaxGpuDeviceSelection(
        native_ordinal, native_api, True, False
    )
    return _execute_internal_selftest_route(
        repository_root,
        numeric_mode,
        ExecutionTarget.max_gpu(Optional(device)),
        "selftest_max_internal_mode_not_selected",
    )
