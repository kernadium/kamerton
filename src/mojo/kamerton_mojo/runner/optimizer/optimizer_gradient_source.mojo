"""Upload authenticated FP32 supplied gradients into ModelOptimizerOps buffers."""

from std.collections import List

from kamerton_mojo.configuration import (
    ModelConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerOps,
)
from kamerton_mojo.engine.device_backend import ModelExecutionFailure
from kamerton_mojo.engine.model_backward_result import ModelGradientBuffer
from kamerton_mojo.tensorpack import TensorRecord


def _find_gradient_record_index(
    records: List[TensorRecord], canonical_name: String
) raises ModelExecutionFailure -> Int:
    var matched = -1
    for rec_idx in range(len(records)):
        if records[rec_idx].name() == canonical_name:
            if matched >= 0:
                raise ModelExecutionFailure.execution(
                    "optimizer:gradient_inventory_mismatch"
                )
            matched = rec_idx
    if matched < 0:
        raise ModelExecutionFailure.execution(
            "optimizer:gradient_inventory_mismatch"
        )
    return matched


def upload_supplied_gradients[
    Ops: ModelOptimizerOps
](
    mut ops: Ops,
    mut backend: Ops.Backend,
    model: ModelConfiguration,
    records: List[TensorRecord],
) raises ModelExecutionFailure -> List[ModelGradientBuffer[Ops.Backend]]:
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise ModelExecutionFailure.execution(
            "optimizer:parameter_plan_refused"
        )
    if len(records) != Int(plan.descriptor_count()):
        raise ModelExecutionFailure.execution(
            "optimizer:gradient_inventory_mismatch"
        )
    var gradients = List[ModelGradientBuffer[Ops.Backend]](
        capacity=len(records)
    )
    for desc_idx in range(len(records)):
        var expected_name: String
        var expected_dims: List[UInt64]
        var expected_count: Int
        try:
            var desc = plan.descriptor_at(Int64(desc_idx))
            expected_name = desc.canonical_name()
            expected_dims = desc.shape().dimensions()
            expected_count = Int(desc.shape().checked_element_count())
        except _:
            raise ModelExecutionFailure.execution(
                "optimizer:gradient_record_refused"
            )
        var rec_idx = _find_gradient_record_index(records, expected_name)
        var dtype_id = records[rec_idx].element_data_type().identifier()
        var dims = records[rec_idx].shape()
        var payload = records[rec_idx].payload()
        if dtype_id != "fp32" or dims != expected_dims:
            raise ModelExecutionFailure.execution(
                "optimizer:gradient_inventory_mismatch"
            )
        if len(payload) != expected_count * 4:
            raise ModelExecutionFailure.execution(
                "optimizer:gradient_payload_size_mismatch"
            )
        var words = List[UInt32](capacity=expected_count)
        for elem in range(expected_count):
            var off = 4 * elem
            var bits = (
                UInt32(payload[off])
                | (UInt32(payload[off + 1]) << UInt32(8))
                | (UInt32(payload[off + 2]) << UInt32(16))
                | (UInt32(payload[off + 3]) << UInt32(24))
            )
            if (bits & UInt32(0x7F800000)) == UInt32(0x7F800000):
                raise ModelExecutionFailure.non_finite(
                    "optimizer:gradient_nonfinite_refused"
                )
            words.append(bits)
        var buf: Ops.Backend.F32
        try:
            buf = ops.upload_f32_words(backend, words)
        except error:
            raise ModelExecutionFailure.execution(String(error))
        gradients.append(
            ModelGradientBuffer[Ops.Backend](expected_name, dims, buf^)
        )
    return gradients^
