"""Private retained execution-owner observation, not public route activation.

Caller has actually executed the mandatory operation on this engine owner and
retains its explicit selected-device mapping. Raw observation is not capability
PASS or a physical UUID. The scheme stamp does not activate a provider route.
"""

from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
    max_gpu_device_identity,
)
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.runner.device.target_tuple import (
    encode_private_max_gpu_target_tuple,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
)


def observe_private_max_gpu_target[
    dtype: DType
](
    engine: ModelEngine[MaxGpuComputeBackend[dtype]],
    selected_device_id: Int,
    selected_api: String,
) raises OperationFailure -> List[UInt8]:
    var api: String
    var name: String
    var ordinal: Int64
    try:
        var identity = max_gpu_device_identity(engine._backend)
        api = identity[0]
        name = identity[1]
        ordinal = identity[2]
    except _:
        raise _unimplemented("max_target_runtime_observation_unavailable")
    if (
        selected_device_id < 0
        or ordinal < 0
        or selected_api != "hip"
        or api != selected_api
        or ordinal != Int64(selected_device_id)
        or name.byte_length() == 0
    ):
        raise _unimplemented("max_target_selected_owner_identity_mismatch")
    return encode_private_max_gpu_target_tuple(api, ordinal, name)
