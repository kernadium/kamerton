"""MAX GPU entry points dispatching single-source GRAPH-001 kernels."""

from max.gpu import block_dim, block_idx, thread_idx
from std.atomic import Atomic, Ordering
from std.math import isfinite
from std.memory import Pointer

from kamerton_mojo.kernels.core.backward_kernels import (
    add_gradients_element,
    copy_observation_fp32_element,
    output_bias_gradient_feature,
    residual_backward_element,
    rms_norm_input_gradient_row,
    rms_norm_scale_gradient_feature,
    swiglu_backward_element,
)
from kamerton_mojo.kernels.core.forward_kernels import (
    residual_forward_element,
    rms_norm_forward_row,
    round_fp32_to_bf16_element,
    swiglu_forward_element,
)
from kamerton_mojo.kernels.core.loss_kernels import (
    mean_row_loss_fp32_reduce,
    mean_squared_error_backward_element,
    mean_squared_error_forward_reduce,
    softmax_cross_entropy_backward_element,
    softmax_cross_entropy_forward_row,
)


comptime DeviceFloat32Pointer = Pointer[Float32, MutAnyOrigin]
comptime DeviceBFloat16Pointer = Pointer[BFloat16, MutAnyOrigin]
comptime DeviceInt32Pointer = Pointer[Int32, MutAnyOrigin]
comptime DeviceUInt32Pointer = Pointer[UInt32, MutAnyOrigin]
comptime DeviceUInt8Pointer = Pointer[UInt8, MutAnyOrigin]


def rms_norm_forward_device_kernel[
    storage_dtype: DType
](
    residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    normalization_scale: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    normalized: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    mean_square: DeviceFloat32Pointer,
    inverse_root_mean_square: DeviceFloat32Pointer,
    batch_size: Int32,
    model_width: Int32,
    rms_epsilon: Float32,
):
    """Store ordered fp32 RMS statistics and resolved-dtype normalized rows."""

    var batch_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if batch_index >= Int(batch_size):
        return
    _ = rms_norm_forward_row[storage_dtype](
        batch_index,
        residual_stream,
        normalization_scale,
        normalized,
        mean_square,
        inverse_root_mean_square,
        Int(model_width),
        rms_epsilon,
    )


def swiglu_forward_device_kernel[
    storage_dtype: DType
](
    up_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    gate_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    gated_activation: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    element_count: Int32,
):
    """Evaluate raw-gate SiLU and store only the compound activation."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    swiglu_forward_element[storage_dtype](
        logical_index, up_projection, gate_projection, gated_activation
    )


def residual_forward_device_kernel[
    storage_dtype: DType
](
    residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    down_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    next_residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    element_count: Int32,
):
    """Store one residual add for every independent logical element."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    residual_forward_element[storage_dtype](
        logical_index, residual_stream, down_projection, next_residual_stream
    )


def round_fp32_to_bf16_device_kernel(
    source: DeviceFloat32Pointer,
    destination: DeviceBFloat16Pointer,
    element_count: Int32,
):
    """Round one fp32 master operand copy into bf16 device storage."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    round_fp32_to_bf16_element(logical_index, source, destination)


def record_first_non_finite_device_kernel[
    storage_dtype: DType
](
    values: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    element_count: Int32,
    status: DeviceInt32Pointer,
    failure_code: Int32,
):
    """Scan all elements in parallel and atomically retain the first failure."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    if Atomic[Int32].load[ordering=Ordering.RELAXED](status) != 0:
        return
    if not isfinite(Float32(values.unsafe_offset(logical_index)[])):
        var expected = Int32(0)
        _ = Atomic[Int32].compare_exchange[
            DType.int32,
            success_ordering=Ordering.RELAXED,
            failure_ordering=Ordering.RELAXED,
        ](status, expected, failure_code)


def mean_squared_error_device_kernel[
    storage_dtype: DType
](
    prediction: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    target: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    loss: DeviceFloat32Pointer,
    status: DeviceInt32Pointer,
    element_count: Int32,
):
    """Reduce all prediction errors in ascending ordered fp32 arithmetic."""

    if thread_idx.x != 0 or block_idx.x != 0 or status[] != 0:
        return
    loss[] = mean_squared_error_forward_reduce[storage_dtype](
        prediction, target, Int(element_count)
    )[0]


def validate_class_indices_device_kernel(
    class_index: DeviceUInt32Pointer,
    status: DeviceInt32Pointer,
    batch_size: Int32,
    output_width: Int32,
    failure_code: Int32,
):
    """Validate all class indices in parallel and atomically retain failure."""

    var batch_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if batch_index >= Int(batch_size):
        return
    if Atomic[Int32].load[ordering=Ordering.RELAXED](status) != 0:
        return
    if class_index.unsafe_offset(batch_index)[] >= UInt32(output_width):
        var expected = Int32(0)
        _ = Atomic[Int32].compare_exchange[
            DType.int32,
            success_ordering=Ordering.RELAXED,
            failure_ordering=Ordering.RELAXED,
        ](status, expected, failure_code)


def softmax_cross_entropy_rows_device_kernel[
    logits_storage_dtype: DType,
    probability_storage_dtype: DType,
](
    logits: Pointer[Scalar[logits_storage_dtype], MutAnyOrigin],
    class_index: DeviceUInt32Pointer,
    row_exponentials: DeviceFloat32Pointer,
    softmax_probability: Pointer[
        Scalar[probability_storage_dtype], MutAnyOrigin
    ],
    row_loss: DeviceFloat32Pointer,
    status: DeviceInt32Pointer,
    batch_size: Int32,
    output_width: Int32,
):
    """Store stable probabilities and one fp32 loss per row in canonical order."""

    var batch_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if batch_index >= Int(batch_size) or status[] != 0:
        return
    _ = softmax_cross_entropy_forward_row[
        logits_storage_dtype, probability_storage_dtype
    ](
        batch_index,
        logits,
        class_index,
        row_exponentials,
        softmax_probability,
        row_loss,
        Int(output_width),
    )


def mean_row_loss_fp32_device_kernel(
    row_loss: DeviceFloat32Pointer,
    loss: DeviceFloat32Pointer,
    status: DeviceInt32Pointer,
    batch_size: Int32,
):
    """Reduce stored row losses in ascending fp32 order."""

    if thread_idx.x != 0 or block_idx.x != 0 or status[] != 0:
        return
    loss[] = mean_row_loss_fp32_reduce(row_loss, Int(batch_size))[0]


def _mean_squared_error_backward_device_kernel[
    storage_dtype: DType
](
    prediction: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    target: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    prediction_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    element_count: Int32,
):
    """Store d_prediction = 2*(prediction-target)/count at the resolved boundary."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    _ = mean_squared_error_backward_element[storage_dtype](
        logical_index,
        prediction,
        target,
        prediction_gradient,
        Int(element_count),
        Float32(1),
    )


def softmax_cross_entropy_backward_device_kernel[
    probability_storage_dtype: DType,
    gradient_storage_dtype: DType,
](
    softmax_probability: Pointer[
        Scalar[probability_storage_dtype], MutAnyOrigin
    ],
    class_index: DeviceUInt32Pointer,
    logits_gradient: Pointer[Scalar[gradient_storage_dtype], MutAnyOrigin],
    batch_size: Int32,
    output_width: Int32,
):
    """Store (probability-one_hot(class))/batch_size elementwise."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    var element_count = Int(batch_size) * Int(output_width)
    if logical_index >= element_count:
        return
    _ = softmax_cross_entropy_backward_element[
        probability_storage_dtype, gradient_storage_dtype
    ](
        logical_index,
        softmax_probability,
        class_index,
        logits_gradient,
        Int(batch_size),
        Int(output_width),
        Float32(1),
    )


def _output_bias_gradient_device_kernel[
    storage_dtype: DType
](
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    bias_gradient: DeviceFloat32Pointer,
    batch_size: Int32,
    output_width: Int32,
):
    """d_bias[j] = sum_b d_output[b,j], in ascending b with fp32 accumulation."""

    var output_feature = Int(block_idx.x * block_dim.x + thread_idx.x)
    if output_feature >= Int(output_width):
        return
    output_bias_gradient_feature[storage_dtype](
        output_feature,
        result_gradient,
        bias_gradient,
        Int(batch_size),
        Int(output_width),
    )


def _residual_backward_device_kernel[
    storage_dtype: DType
](
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    residual_stream_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    down_projection_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    element_count: Int32,
):
    """For y = residual + down, publish two fresh exact copies of d_y."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    residual_backward_element[storage_dtype](
        logical_index,
        result_gradient,
        residual_stream_gradient,
        down_projection_gradient,
    )


def _swiglu_backward_device_kernel[
    storage_dtype: DType
](
    up_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    gate_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    up_projection_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    gate_projection_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    element_count: Int32,
):
    """For y = up*SiLU(gate), store d_up and d_gate without an intermediate store."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    swiglu_backward_element[storage_dtype](
        logical_index,
        up_projection,
        gate_projection,
        result_gradient,
        up_projection_gradient,
        gate_projection_gradient,
    )


def _add_gradients_device_kernel[
    storage_dtype: DType
](
    left_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    right_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    element_count: Int32,
):
    """Store one fresh d_left + d_right, with fp32 addition before storage cast."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    add_gradients_element[storage_dtype](
        logical_index, left_gradient, right_gradient, result_gradient
    )


def copy_observation_fp32_device_kernel(
    source: DeviceFloat32Pointer,
    destination: DeviceFloat32Pointer,
    destination_offset: Int32,
    element_count: Int32,
):
    """Copy one completed device store into the final observation packet."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    copy_observation_fp32_element(
        logical_index, source, destination, Int(destination_offset)
    )


def _rms_norm_input_gradient_device_kernel[
    storage_dtype: DType
](
    residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    normalization_scale: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    inverse_root_mean_square: DeviceFloat32Pointer,
    input_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    batch_size: Int32,
    model_width: Int32,
):
    """Dispatch single-source RMSNorm input-gradient row evaluation on device."""

    var batch_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if batch_index >= Int(batch_size):
        return
    _ = rms_norm_input_gradient_row[storage_dtype](
        batch_index,
        residual_stream,
        normalization_scale,
        result_gradient,
        inverse_root_mean_square,
        input_gradient,
        Int(model_width),
    )


def _rms_norm_scale_gradient_device_kernel[
    storage_dtype: DType
](
    residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    inverse_root_mean_square: DeviceFloat32Pointer,
    normalization_scale_gradient: DeviceFloat32Pointer,
    batch_size: Int32,
    model_width: Int32,
):
    """Dispatch single-source RMSNorm scale-gradient reduction on device."""

    var model_feature = Int(block_idx.x * block_dim.x + thread_idx.x)
    if model_feature >= Int(model_width):
        return
    rms_norm_scale_gradient_feature[storage_dtype](
        model_feature,
        residual_stream,
        result_gradient,
        inverse_root_mean_square,
        normalization_scale_gradient,
        Int(batch_size),
        Int(model_width),
    )
