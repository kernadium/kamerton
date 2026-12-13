"""Private MAX row/device-map admission; no catalog or capability activation.

Mapping evidence is supplied by the current-process selection owner. This pure
adapter neither discovers hardware nor turns a caller declaration into evidence.
"""

from kamerton_mojo.configuration import ExecutionConfiguration
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
)
from kamerton_mojo.runner.types import EngineRequest, RequestedExecution
from kamerton_mojo.engine.max_gpu.max_gpu_execution_routes import (
    MaxGpuForwardRoute,
    max_gpu_forward_numeric_route_admitted,
    max_gpu_forward_target_route_admitted,
)


@fieldwise_init
struct PrivateMaxGpuDeviceSelection(ImplicitlyCopyable):
    """Explicit single-visible-HIP mapping for prospective mojo route rows."""

    var native_ordinal: Int
    var native_api: String
    var mapping_observed: Bool
    var persistent_identity_required: Bool


def _private_max_route(execution: RequestedExecution) -> MaxGpuForwardRoute:
    return MaxGpuForwardRoute(
        route=execution.route(),
        master=execution.master_dtype(),
        compute=execution.compute_dtype(),
        accumulation=execution.accumulation_dtype(),
        storage=execution.storage_dtype(),
        materialization=execution.materialization_permission(),
    )


def admit_private_max_gpu_execution_shape(
    execution: RequestedExecution,
) raises OperationFailure:
    """Pure prospective build row shape; not a device observation/admission."""
    var route = _private_max_route(execution)
    if not max_gpu_forward_target_route_admitted(
        route
    ) or not max_gpu_forward_numeric_route_admitted(route):
        raise _unimplemented("max_selected_execution_not_implemented")


def require_admitted_numeric_route(
    execution: ExecutionConfiguration, refusal: String
) raises OperationFailure -> String:
    """Return the compute dtype of an admitted numeric execution tuple.

    Every CPU and MAX GPU operation admits the same numeric tuple: FP32 masters
    and accumulation, FP32 or BF16 compute equal to storage, and no
    materialization.
    """
    var compute = execution.compute_data_type().identifier()
    if not max_gpu_forward_numeric_route_admitted(
        MaxGpuForwardRoute.from_execution(execution)
    ):
        raise _unimplemented(refusal)
    return compute


def admit_private_max_gpu_selected_execution(
    execution: RequestedExecution,
    selection: PrivateMaxGpuDeviceSelection,
) raises OperationFailure:
    admit_private_max_gpu_execution_shape(execution)
    # Contract: initial prospective rows cover only the sole visible HIP ordinal.
    # Zero is a native ordinal, never an inferred architecture or persistent ID.
    if (
        selection.native_ordinal != 0
        or selection.native_api != "hip"
        or not selection.mapping_observed
        or selection.persistent_identity_required
    ):
        raise _unimplemented("max_selected_device_mapping_not_implemented")


def private_max_gpu_device_selection(
    request: EngineRequest,
    selection: Optional[PrivateMaxGpuDeviceSelection],
) raises OperationFailure -> PrivateMaxGpuDeviceSelection:
    if selection:
        var selected = selection.value()
        admit_private_max_gpu_selected_execution(
            request.requested_execution(), selected
        )
        return selected
    # Existing CPU-labelled private numerical fixtures explicitly bypass catalog
    # admission. Preserve those fixtures, without claiming their default is mapped.
    return PrivateMaxGpuDeviceSelection(0, "hip", False, False)
