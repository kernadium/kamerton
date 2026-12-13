"""Single-source GRAPH-001 loss forward and reverse bodies for CPU and MAX GPU."""

from std.math import isfinite
from std.memory import Pointer

from kamerton_mojo.data_type.ordered_fp32 import (
    _add32 as _ordered_add,
    _divide32 as _ordered_divide,
    _subtract32 as _ordered_subtract,
)
from kamerton_mojo.kernels.common_elementwise import (
    _cross_entropy_reverse,
    _log1p_denominator,
    _mean_squared_error_reverse,
    _prediction_error,
    _shifted_exponential,
    _squared_error,
)
from kamerton_mojo.kernels.core.forward_kernels import (
    load_storage_fp32,
    round_fp32_to_storage,
)


@always_inline
def mean_squared_error_forward_reduce[
    storage_dtype: DType
](
    prediction: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    target: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    element_count: Int,
) -> Tuple[Float32, Bool]:
    """Reduce MSE in ascending ordered fp32 arithmetic with intermediate check."""

    var squared_error_sum = Float32(0)
    var all_finite = True
    for logical_index in range(element_count):
        var error = _prediction_error(
            load_storage_fp32[storage_dtype](
                prediction.unsafe_offset(logical_index)[]
            ),
            load_storage_fp32[storage_dtype](
                target.unsafe_offset(logical_index)[]
            ),
        )
        var squared_error = _squared_error(error)
        squared_error_sum = _ordered_add(squared_error_sum, squared_error)
        if not (
            isfinite(error)
            and isfinite(squared_error)
            and isfinite(squared_error_sum)
        ):
            all_finite = False
    var loss = _ordered_divide(squared_error_sum, Float32(element_count))
    return (loss, all_finite and isfinite(loss))


@always_inline
def mean_squared_error_backward_element[
    storage_dtype: DType,
](
    logical_index: Int,
    prediction: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    target: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    prediction_gradient: Pointer[Scalar[storage_dtype], MutAnyOrigin],
    element_count: Int,
    upstream_gradient: Float32,
) -> Bool:
    """Store d_prediction = upstream * 2*(prediction-target)/count."""

    var reverse = _mean_squared_error_reverse(
        load_storage_fp32[storage_dtype](
            prediction.unsafe_offset(logical_index)[]
        ),
        load_storage_fp32[storage_dtype](target.unsafe_offset(logical_index)[]),
        Float32(element_count),
        upstream_gradient,
    )
    prediction_gradient.unsafe_offset(logical_index)[] = round_fp32_to_storage[
        storage_dtype
    ](reverse[3])
    return (
        isfinite(reverse[0])
        and isfinite(reverse[1])
        and isfinite(reverse[2])
        and isfinite(reverse[3])
    )


@always_inline
def softmax_cross_entropy_forward_row[
    logits_storage_dtype: DType,
    probability_storage_dtype: DType,
](
    batch_index: Int,
    logits: Pointer[Scalar[logits_storage_dtype], MutAnyOrigin],
    class_index: Pointer[UInt32, MutAnyOrigin],
    row_exponentials: Pointer[Float32, MutAnyOrigin],
    softmax_probability: Pointer[
        Scalar[probability_storage_dtype], MutAnyOrigin
    ],
    row_loss: Pointer[Float32, MutAnyOrigin],
    output_width: Int,
) -> Bool:
    """Store stable softmax probabilities and pure-binary32 log1p row loss."""

    var row_start = batch_index * output_width
    var row_maximum = load_storage_fp32[logits_storage_dtype](
        logits.unsafe_offset(row_start)[]
    )
    for output_index in range(1, output_width):
        var candidate = load_storage_fp32[logits_storage_dtype](
            logits.unsafe_offset(row_start + output_index)[]
        )
        if candidate > row_maximum:
            row_maximum = candidate

    # Skip only the first row maximum so log1p(non_maximum_sum) avoids
    # binary32 1 + small cancellation while keeping the full shifted
    # denominator for probabilities.
    var denominator = Float32(0)
    var non_maximum_sum = Float32(0)
    var seen_maximum = False
    var all_finite = True
    for output_index in range(output_width):
        var offset = row_start + output_index
        var logit = load_storage_fp32[logits_storage_dtype](
            logits.unsafe_offset(offset)[]
        )
        var shifted = _ordered_subtract(logit, row_maximum)
        var exponential = _shifted_exponential(shifted)
        row_exponentials.unsafe_offset(offset)[] = exponential
        denominator = _ordered_add(denominator, exponential)
        if not seen_maximum and logit == row_maximum:
            seen_maximum = True
        else:
            non_maximum_sum = _ordered_add(non_maximum_sum, exponential)
        if not (
            isfinite(shifted)
            and isfinite(exponential)
            and isfinite(denominator)
            and isfinite(non_maximum_sum)
        ):
            all_finite = False

    if denominator <= 0:
        all_finite = False
    for output_index in range(output_width):
        var offset = row_start + output_index
        var prob = _ordered_divide(
            row_exponentials.unsafe_offset(offset)[], denominator
        )
        if not isfinite(prob):
            all_finite = False
        softmax_probability.unsafe_offset(offset)[] = round_fp32_to_storage[
            probability_storage_dtype
        ](prob)

    var selected = Int(class_index.unsafe_offset(batch_index)[])
    var selected_logit = load_storage_fp32[logits_storage_dtype](
        logits.unsafe_offset(row_start + selected)[]
    )
    var log_denominator = _log1p_denominator(non_maximum_sum)
    var selected_delta = _ordered_subtract(row_maximum, selected_logit)
    var loss_value = _ordered_add(log_denominator, selected_delta)
    row_loss.unsafe_offset(batch_index)[] = loss_value
    return (
        all_finite
        and isfinite(log_denominator)
        and isfinite(selected_delta)
        and isfinite(loss_value)
    )


@always_inline
def mean_row_loss_fp32_reduce(
    row_loss: Pointer[Float32, MutAnyOrigin],
    batch_size: Int,
) -> Tuple[Float32, Bool]:
    """Reduce stored row losses in ascending fp32 order."""

    var loss_sum = Float32(0)
    var all_finite = True
    for batch_index in range(batch_size):
        loss_sum = _ordered_add(loss_sum, row_loss.unsafe_offset(batch_index)[])
        if not isfinite(loss_sum):
            all_finite = False
    var mean_loss = _ordered_divide(loss_sum, Float32(batch_size))
    return (mean_loss, all_finite and isfinite(mean_loss))


@always_inline
def softmax_cross_entropy_backward_element[
    probability_storage_dtype: DType,
    gradient_storage_dtype: DType,
](
    logical_index: Int,
    softmax_probability: Pointer[
        Scalar[probability_storage_dtype], MutAnyOrigin
    ],
    class_index: Pointer[UInt32, MutAnyOrigin],
    logits_gradient: Pointer[Scalar[gradient_storage_dtype], MutAnyOrigin],
    batch_size: Int,
    output_width: Int,
    upstream_gradient: Float32,
) -> Bool:
    """Store (probability - one_hot(class)) / batch_size * upstream."""

    var batch_index = logical_index // output_width
    var output_index = logical_index % output_width
    var selected_indicator = Float32(1) if UInt32(
        output_index
    ) == class_index.unsafe_offset(batch_index)[] else Float32(0)
    var reverse = _cross_entropy_reverse(
        load_storage_fp32[probability_storage_dtype](
            softmax_probability.unsafe_offset(logical_index)[]
        ),
        selected_indicator,
        Float32(batch_size),
        upstream_gradient,
    )
    logits_gradient.unsafe_offset(logical_index)[] = round_fp32_to_storage[
        gradient_storage_dtype
    ](reverse[2])
    return (
        isfinite(reverse[0]) and isfinite(reverse[1]) and isfinite(reverse[2])
    )
