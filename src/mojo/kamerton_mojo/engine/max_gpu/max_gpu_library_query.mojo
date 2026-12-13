"""Actual same-owner route observations, pending compiled closure proof.

Run only existing projection kernels. A verified known answer identifies the
executed project-owned route; it does not establish hardware library absence.
No negative boolean is released here: the runner must also authenticate actual
emitted-code and link-closure evidence for this running application.
"""

from max.gpu.host import DeviceContext
from std.memory import bitcast
from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityDisposition,
    MaxGpuPredicateObservation,
)
from kamerton_mojo.engine.max_gpu.max_gpu_execution_routes import (
    max_gpu_compute_route_admitted,
)
from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    enqueue_max_gpu_projection,
)
from kamerton_mojo.engine._internal.native_gpu_matrix_storage import (
    _MaxGpuMatrixWorkspace,
)


def _observe_owned_projection[
    dtype: DType
](context: DeviceContext,) raises -> String:
    var left = context.enqueue_create_host_buffer[dtype](6)
    var right = context.enqueue_create_host_buffer[dtype](3)
    var output = context.enqueue_create_host_buffer[dtype](2)
    var device_left = context.enqueue_create_buffer[dtype](6)
    var device_right = context.enqueue_create_buffer[dtype](3)
    var device_output = context.enqueue_create_buffer[dtype](2)
    context.synchronize()
    var values: List[Float32] = [1, 1, -2, 1, 2, -2]
    for index in range(6):
        left[index] = Scalar[dtype](values[index])
    for index in range(3):
        right[index] = Scalar[dtype](1)
    context.enqueue_copy(dst_buf=device_left, src_buf=left)
    context.enqueue_copy(dst_buf=device_right, src_buf=right)
    var workspace = _MaxGpuMatrixWorkspace(context, 2, 6)
    enqueue_max_gpu_projection[dtype](
        context, workspace, device_left, device_right, device_output, 2, 3, 1
    )
    context.enqueue_copy(dst_buf=output, src_buf=device_output)
    context.synchronize()
    comptime if dtype == DType.float32:
        var first = UInt32(bitcast[DType.uint32](output[0]))
        var second = UInt32(bitcast[DType.uint32](output[1]))
        if first != 0 or second != UInt32(0x3F800000):
            raise Error("max_owned_projection_known_answer_mismatch")
        return (
            "max_owned_fp32_projection_kat_raw_words:"
            + String(first)
            + ":"
            + String(second)
        )
    else:
        var first = UInt32(bitcast[DType.uint16](output[0]))
        var second = UInt32(bitcast[DType.uint16](output[1]))
        if first != 0 or second != UInt32(0x3F80):
            raise Error("max_owned_projection_known_answer_mismatch")
        return (
            "max_owned_bf16_projection_kat_raw_words:"
            + String(first)
            + ":"
            + String(second)
        )


def query_max_library_route(
    context: DeviceContext, dtype: String
) -> MaxGpuPredicateObservation:
    var detail = String("max_library_route_observation_unavailable")
    if not max_gpu_compute_route_admitted(dtype):
        if dtype == "fp16":
            # This exact selector also governs numerical request admission.
            # It is an executed dispatch refusal, not an fp16 hardware verdict.
            detail = "max_owned_fp16_compute_dispatch_refused"
    else:
        try:
            if dtype == "bf16":
                detail = _observe_owned_projection[DType.bfloat16](context)
            elif dtype == "fp32":
                detail = _observe_owned_projection[DType.float32](context)
        except _:
            # Failed execution cannot establish either true or false.
            pass
    return MaxGpuPredicateObservation(
        dtype,
        "library_accelerated",
        MaxGpuCapabilityDisposition.unknown,
        "max_owned_compute_dispatch_and_projection_query_v1",
        detail,
    )
