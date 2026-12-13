"""Single-source GRAPH-001 reverse kernel bodies shared by CPU and MAX GPU."""

from std.math import isfinite
from std.memory import Pointer

from kamerton_mojo.data_type.ordered_fp32 import (
    _add32 as _ordered_add,
    _divide32 as _ordered_divide,
)
from kamerton_mojo.kernels.common_elementwise import (
    _residual_value,
    _rms_input_gradient,
    _rms_inverse_cubed,
    _rms_projection_contribution,
    _rms_scale_contribution,
    _swiglu_reverse,
)
from kamerton_mojo.kernels.core.forward_kernels import (
    load_storage_fp32,
    round_fp32_to_storage,
)


@always_inline
def rms_norm_input_gradient_row[
    storage_dtype: DType
](
    batch_index: Int,
    residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    normalization_scale: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    inverse_root_mean_square: Pointer[Float32, MutAnyOrigin],
    input_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    model_width: Int,
) -> Bool:
    """Compute one RMSNorm input-gradient row and return intermediate finiteness."""

    var row_start = batch_index * model_width
    var projection_sum = Float32(0)
    for model_feature in range(model_width):
        var logical_index = row_start + model_feature
        projection_sum = _ordered_add(
            projection_sum,
            _rms_projection_contribution(
                load_storage_fp32[storage_dtype](
                    result_gradient.unsafe_offset(logical_index)[]
                ),
                load_storage_fp32[storage_dtype](
                    normalization_scale.unsafe_offset(model_feature)[]
                ),
                load_storage_fp32[storage_dtype](
                    residual_stream.unsafe_offset(logical_index)[]
                ),
            ),
        )
    var projection = _ordered_divide(projection_sum, Float32(model_width))
    var inverse = inverse_root_mean_square.unsafe_offset(batch_index)[]
    var inverse_cubed = _rms_inverse_cubed(inverse)
    var intermediates_finite = (
        isfinite(projection_sum)
        and isfinite(projection)
        and isfinite(inverse_cubed)
    )
    for model_feature in range(model_width):
        var logical_index = row_start + model_feature
        var gradient = _rms_input_gradient(
            load_storage_fp32[storage_dtype](
                result_gradient.unsafe_offset(logical_index)[]
            ),
            load_storage_fp32[storage_dtype](
                normalization_scale.unsafe_offset(model_feature)[]
            ),
            load_storage_fp32[storage_dtype](
                residual_stream.unsafe_offset(logical_index)[]
            ),
            inverse,
            inverse_cubed,
            projection,
        )
        input_gradient.unsafe_offset(logical_index)[] = round_fp32_to_storage[
            storage_dtype
        ](gradient)
    return intermediates_finite


@always_inline
def rms_norm_scale_gradient_feature[
    storage_dtype: DType
](
    model_feature: Int,
    residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    inverse_root_mean_square: Pointer[Float32, MutAnyOrigin],
    normalization_scale_gradient: Pointer[Float32, MutAnyOrigin],
    batch_size: Int,
    model_width: Int,
):
    """Reduce d_scale[j] = sum_b dy[b,j]*x[b,j]*inv[b] in ascending batch order."""

    var accumulator = Float32(0)
    for batch_index in range(batch_size):
        var logical_index = batch_index * model_width + model_feature
        accumulator = _ordered_add(
            accumulator,
            _rms_scale_contribution(
                load_storage_fp32[storage_dtype](
                    result_gradient.unsafe_offset(logical_index)[]
                ),
                load_storage_fp32[storage_dtype](
                    residual_stream.unsafe_offset(logical_index)[]
                ),
                inverse_root_mean_square.unsafe_offset(batch_index)[],
            ),
        )
    normalization_scale_gradient.unsafe_offset(model_feature)[] = accumulator


@always_inline
def swiglu_backward_element[
    storage_dtype: DType
](
    logical_index: Int,
    up_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    gate_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    up_projection_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    gate_projection_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
):
    """Store compound SwiGLU d_up and d_gate without intermediate activation store."""

    var upstream = load_storage_fp32[storage_dtype](
        result_gradient.unsafe_offset(logical_index)[]
    )
    var gate = load_storage_fp32[storage_dtype](
        gate_projection.unsafe_offset(logical_index)[]
    )
    var gradients = _swiglu_reverse(
        load_storage_fp32[storage_dtype](
            up_projection.unsafe_offset(logical_index)[]
        ),
        gate,
        upstream,
    )
    up_projection_gradient.unsafe_offset(
        logical_index
    )[] = round_fp32_to_storage[storage_dtype](gradients[0])
    gate_projection_gradient.unsafe_offset(
        logical_index
    )[] = round_fp32_to_storage[storage_dtype](gradients[1])


@always_inline
def residual_backward_element[
    storage_dtype: DType
](
    logical_index: Int,
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    residual_stream_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    down_projection_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
):
    """Publish two fresh exact copies of d_y for y = residual + down."""

    var gradient = result_gradient.unsafe_offset(logical_index)[]
    residual_stream_gradient.unsafe_offset(logical_index)[] = gradient
    down_projection_gradient.unsafe_offset(logical_index)[] = gradient


@always_inline
def add_gradients_element[
    storage_dtype: DType
](
    logical_index: Int,
    left_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    right_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
):
    """Store d_left + d_right with fp32 addition before storage cast."""

    result_gradient.unsafe_offset(logical_index)[] = round_fp32_to_storage[
        storage_dtype
    ](
        _residual_value(
            load_storage_fp32[storage_dtype](
                left_gradient.unsafe_offset(logical_index)[]
            ),
            load_storage_fp32[storage_dtype](
                right_gradient.unsafe_offset(logical_index)[]
            ),
        )
    )


@always_inline
def output_bias_gradient_feature[
    storage_dtype: DType
](
    output_feature: Int,
    result_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    bias_gradient: Pointer[Float32, MutAnyOrigin],
    batch_size: Int,
    output_width: Int,
):
    """Reduce d_bias[j] = sum_b d_output[b,j] in ascending batch order."""

    var accumulator = Float32(0)
    for batch_index in range(batch_size):
        accumulator = _ordered_add(
            accumulator,
            load_storage_fp32[storage_dtype](
                result_gradient.unsafe_offset(
                    batch_index * output_width + output_feature
                )[]
            ),
        )
    bias_gradient.unsafe_offset(output_feature)[] = accumulator


@always_inline
def copy_observation_fp32_element(
    logical_index: Int,
    source: Pointer[Float32, MutAnyOrigin],
    destination: Pointer[Float32, MutAnyOrigin],
    destination_offset: Int,
):
    """Copy one completed fp32 value into the observation buffer."""

    destination.unsafe_offset(
        destination_offset + logical_index
    )[] = source.unsafe_offset(logical_index)[]
