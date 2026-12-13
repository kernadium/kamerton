"""Single-source GRAPH-001 forward kernel bodies shared by CPU and MAX GPU."""

from std.math import isfinite
from std.memory import Pointer, bitcast

from kamerton_mojo.data_type.ordered_fp32 import (
    _add32 as _ordered_add,
    _divide32 as _ordered_divide,
)
from kamerton_mojo.kernels.common_elementwise import (
    _residual_value,
    _rms_inverse,
    _rms_normalized,
    _rms_square_sum,
    _swiglu_value,
)


@always_inline
def load_storage_fp32[
    storage_dtype: DType
](value: Scalar[storage_dtype]) -> Float32:
    """Widen storage scalar to fp32 without flushing subnormals."""

    comptime assert (
        storage_dtype == DType.float32 or storage_dtype == DType.bfloat16
    )
    comptime if storage_dtype == DType.bfloat16:
        return bitcast[DType.float32](
            UInt32(bitcast[DType.uint16](value)) << 16
        )
    else:
        return Float32(value)


@always_inline
def round_fp32_to_bf16_bits(value: Float32) -> UInt16:
    """Round fp32 to bfloat16 bits using subnormal-preserving RNE."""

    var bits = bitcast[DType.uint32](value)
    if (bits & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
        return UInt16((bits >> 16) | UInt32(0x0040))
    var bias = UInt32(0x00007FFF) + ((bits >> 16) & UInt32(1))
    return UInt16((bits + bias) >> 16)


@always_inline
def round_fp32_to_storage[
    storage_dtype: DType
](value: Float32) -> Scalar[storage_dtype]:
    """Round fp32 to storage dtype with subnormal-preserving bf16 RNE."""

    comptime assert (
        storage_dtype == DType.float32 or storage_dtype == DType.bfloat16
    )
    comptime if storage_dtype == DType.bfloat16:
        return bitcast[storage_dtype](round_fp32_to_bf16_bits(value))
    else:
        return Scalar[storage_dtype](value)


@always_inline
def rms_norm_forward_row[
    storage_dtype: DType
](
    batch_index: Int,
    residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    normalization_scale: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    normalized: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    mean_square: Pointer[Float32, MutAnyOrigin],
    inverse_root_mean_square: Pointer[Float32, MutAnyOrigin],
    model_width: Int,
    rms_epsilon: Float32,
) -> Bool:
    """Evaluate one ordered RMSNorm row and return whether intermediates stayed finite."""

    var row_start = batch_index * model_width
    var square_sum = Float32(0)
    for model_feature in range(model_width):
        var residual = load_storage_fp32[storage_dtype](
            residual_stream.unsafe_offset(row_start + model_feature)[]
        )
        square_sum = _rms_square_sum(square_sum, residual)
    var row_mean_square = _ordered_divide(square_sum, Float32(model_width))
    var root_argument = _ordered_add(row_mean_square, rms_epsilon)
    var inverse_root = _rms_inverse(root_argument)
    mean_square.unsafe_offset(batch_index)[] = row_mean_square
    inverse_root_mean_square.unsafe_offset(batch_index)[] = inverse_root
    var intermediates_finite = (
        isfinite(square_sum)
        and isfinite(root_argument)
        and isfinite(inverse_root)
    )
    for model_feature in range(model_width):
        var offset = row_start + model_feature
        var scaled = _rms_normalized(
            load_storage_fp32[storage_dtype](
                residual_stream.unsafe_offset(offset)[]
            ),
            inverse_root,
            load_storage_fp32[storage_dtype](
                normalization_scale.unsafe_offset(model_feature)[]
            ),
        )
        normalized.unsafe_offset(offset)[] = round_fp32_to_storage[
            storage_dtype
        ](scaled)
    return intermediates_finite


@always_inline
def swiglu_forward_element[
    storage_dtype: DType
](
    logical_index: Int,
    up_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    gate_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    gated_activation: Pointer[Scalar[storage_dtype], MutAnyOrigin],
):
    """Evaluate raw-gate SiLU and multiply before the sole output store."""

    var gate = load_storage_fp32[storage_dtype](
        gate_projection.unsafe_offset(logical_index)[]
    )
    gated_activation.unsafe_offset(logical_index)[] = round_fp32_to_storage[
        storage_dtype
    ](
        _swiglu_value(
            load_storage_fp32[storage_dtype](
                up_projection.unsafe_offset(logical_index)[]
            ),
            gate,
        )
    )


@always_inline
def residual_forward_element[
    storage_dtype: DType
](
    logical_index: Int,
    residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    down_projection: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    next_residual_stream: Pointer[Scalar[storage_dtype], MutAnyOrigin],
):
    """Store one residual add with fp32 addition before storage cast."""

    var residual_value = load_storage_fp32[storage_dtype](
        residual_stream.unsafe_offset(logical_index)[]
    )
    var projection_value = load_storage_fp32[storage_dtype](
        down_projection.unsafe_offset(logical_index)[]
    )
    next_residual_stream.unsafe_offset(logical_index)[] = round_fp32_to_storage[
        storage_dtype
    ](_residual_value(residual_value, projection_value))


@always_inline
def round_fp32_to_bf16_element(
    logical_index: Int,
    source: Pointer[Float32, MutAnyOrigin],
    destination: Pointer[BFloat16, MutAnyOrigin],
):
    """Round one fp32 value into bfloat16 storage."""

    destination.unsafe_offset(logical_index)[] = round_fp32_to_storage[
        DType.bfloat16
    ](source.unsafe_offset(logical_index)[])
