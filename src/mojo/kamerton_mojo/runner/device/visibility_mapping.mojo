"""Private fresh single-visible-HIP selection, never a persistent physical ID.

Retain exact presence/bytes of visibility controls and the current process PID.
The runtime enumeration is explicit HIP, without constructing a second context.
Changes refuse; no name/architecture parsing or capability PASS is inferred.
"""

from kamerton_mojo.engine.max_gpu.max_gpu_visibility_query import (
    query_max_visible_device_count,
)
from std.ffi import external_call
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
    admit_private_max_gpu_selected_execution,
)
from kamerton_mojo.runner.device.target_observation import (
    observe_private_max_gpu_target,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
)
from kamerton_mojo.runner.native.native_paths import native_environment
from kamerton_mojo.runner.types import EngineRequest


@fieldwise_init
struct PrivateMaxGpuVisibilityMapping(Movable):
    var selection: PrivateMaxGpuDeviceSelection
    var process_id: Int32
    var visible_device_count: Int
    var visibility_values: List[Optional[String]]


def _max_visibility_environment(
    var name: String,
) raises OperationFailure -> Optional[String]:
    try:
        return native_environment(name)
    except _:
        raise _unimplemented("max_visibility_environment_unavailable")


def _max_visibility_values() raises OperationFailure -> List[Optional[String]]:
    var values = List[Optional[String]]()
    for name in [
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
        "HIP_DEVICE_ORDER",
    ]:
        values.append(_max_visibility_environment(name))
    return values^


def _same_max_visibility(
    left: List[Optional[String]], right: List[Optional[String]]
) -> Bool:
    if len(left) != 5 or len(right) != 5:
        return False
    for index in range(len(left)):
        if Bool(left[index]) != Bool(right[index]):
            return False
        if left[index] and left[index].value() != right[index].value():
            return False
    return True


def _validate_visible_device_count(count: Int) raises OperationFailure -> Int:
    """Validate startup GPU count, distinguishing absent from multi-GPU setups."""
    if count <= 0:
        raise _unimplemented("no_compatible_hip_gpu_device_visible")
    if count > 1:
        raise _unimplemented("max_single_visible_device_mapping_required")
    return count


def _max_visible_device_count() raises OperationFailure -> Int:
    var count: Int
    try:
        count = query_max_visible_device_count()
    except _:
        raise _unimplemented("max_gpu_memory_policy_unavailable")
    return _validate_visible_device_count(count)


def capture_private_max_gpu_visibility_mapping(
    request: EngineRequest,
) raises OperationFailure -> PrivateMaxGpuVisibilityMapping:
    var selection = PrivateMaxGpuDeviceSelection(0, "hip", True, False)
    # Shape admission only: this local prospective value is not returned as an
    # observed mapping until the following runtime capture succeeds.
    admit_private_max_gpu_selected_execution(
        request.requested_execution(), selection
    )
    var process = external_call["getpid", Int32]()
    if process <= 0:
        raise _unimplemented("max_visibility_process_identity_unavailable")
    var before = _max_visibility_values()
    var count = _max_visible_device_count()
    var after = _max_visibility_values()
    if not _same_max_visibility(before, after):
        raise _unimplemented("max_visibility_mapping_changed")
    return PrivateMaxGpuVisibilityMapping(selection, process, count, before^)


def require_current_private_max_gpu_visibility(
    mapping: PrivateMaxGpuVisibilityMapping,
    request: EngineRequest,
) raises OperationFailure:
    admit_private_max_gpu_selected_execution(
        request.requested_execution(), mapping.selection
    )
    if (
        external_call["getpid", Int32]() != mapping.process_id
        or mapping.visible_device_count != 1
    ):
        raise _unimplemented("max_visibility_mapping_changed")
    var before = _max_visibility_values()
    var count = _max_visible_device_count()
    var after = _max_visibility_values()
    if (
        count != mapping.visible_device_count
        or not _same_max_visibility(before, after)
        or not _same_max_visibility(mapping.visibility_values, after)
    ):
        raise _unimplemented("max_visibility_mapping_changed")


def observe_private_mapped_max_gpu_target[
    dtype: DType
](
    engine: ModelEngine[MaxGpuComputeBackend[dtype]],
    request: EngineRequest,
    mapping: PrivateMaxGpuVisibilityMapping,
) raises OperationFailure -> List[UInt8]:
    """Caller executed the actual mandatory operation on this retained owner.

    Returns only raw tuple bytes, never a predicate verdict. Registration and
    complete evidence joins remain separately required before public emission.
    """
    require_current_private_max_gpu_visibility(mapping, request)
    return observe_private_max_gpu_target(
        engine,
        mapping.selection.native_ordinal,
        mapping.selection.native_api,
    )
