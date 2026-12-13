"""Typed cache and launch boundary for Triton softmax cross entropy."""

from __future__ import annotations

from dataclasses import dataclass

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass

from .. import _launch_support as launch
from .._nonfinite import (
    NonfinitePhase,
    initialize_nonfinite_flag,
    require_finite_or_defer,
)
from ..cache import KernelExecutionScope
from . import _softmax_cross_entropy_support as support
from ._softmax_cross_entropy_cache import (
    SoftmaxCrossEntropyForwardCache,
    claim_cache,
    create_cache,
    require_cache,
    require_cache_route,
)


@dataclass(frozen=True, slots=True)
class SoftmaxCrossEntropyForwardResult(launch.DirectExecutionResult):
    """Fresh mean loss, probabilities, and their exact matching cache."""

    loss: TensorView
    cache: SoftmaxCrossEntropyForwardCache
    logits_view_class: TensorViewClass
    class_index_view_class: TensorViewClass

    @property
    def softmax_probability(self) -> TensorView:
        return self.cache.softmax_probability


@dataclass(frozen=True, slots=True)
class SoftmaxCrossEntropyBackwardResult(launch.DirectExecutionResult):
    """One fresh logits gradient and its direct upstream layout observation."""

    logits_gradient: TensorView
    loss_gradient_view_class: TensorViewClass


def softmax_cross_entropy_forward(
    logits: TensorView,
    class_index: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> SoftmaxCrossEntropyForwardResult:
    """Evaluate stable row softmax and one ordered batch-mean cross-entropy loss."""

    launch.require_scope(scope)
    tensors = _evaluate_forward(logits, class_index, _finite_phase, retain_probability=True)
    loss = torch_backend.admit_contiguous_tensor(tensors.loss)
    probability = torch_backend.admit_contiguous_tensor(tensors.softmax_probability)
    outputs = (loss, probability)
    support.require_fresh_outputs(
        (logits, class_index),
        outputs,
        "softmax_cross_entropy_forward",
    )
    cache = create_cache(scope, probability, class_index, logits.descriptor.element_dtype)
    return SoftmaxCrossEntropyForwardResult(
        loss,
        cache,
        logits.view_class,
        class_index.view_class,
    )


def softmax_cross_entropy_value(
    logits: TensorView,
    class_index: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> TensorView:
    """Compute stable loss without probability storage or backward authority."""

    tensors = _evaluate_forward(logits, class_index, _finite_phase, retain_probability=False)
    loss = torch_backend.admit_contiguous_tensor(tensors.loss)
    support.require_fresh_outputs((logits, class_index), (loss,), "softmax_cross_entropy_value")
    return loss


def _evaluate_forward(
    logits: TensorView,
    class_index: TensorView,
    finite_phase: NonfinitePhase | None,
    *,
    retain_probability: bool,
) -> support.ForwardTensors:
    support.require_forward_pair(logits, class_index)
    support.require_compute_route(logits, class_index)
    batch_size, output_width = logits.descriptor.shape_dimensions
    support.require_extent((batch_size, output_width))
    support.require_extent((batch_size,))
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_forward_tensors(
        logits,
        batch_size,
        output_width,
        finite_phase,
        retain_probability=retain_probability,
    )
    _launch_forward(kernel_module, logits, class_index, tensors)
    return tensors


def softmax_cross_entropy_backward(
    cache: SoftmaxCrossEntropyForwardCache,
    loss_gradient: TensorView,
    scope: KernelExecutionScope,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> SoftmaxCrossEntropyBackwardResult:
    """Consume exact forward state and evaluate the batch-mean logits gradient."""

    launch.require_scope(scope)
    forward_cache = require_cache(cache, scope)
    require_cache_route(forward_cache)
    probability = forward_cache.softmax_probability
    class_index = forward_cache.class_index
    support.require_retained_pair(probability, class_index)
    support.require_loss_gradient(loss_gradient, probability)
    support.require_extent(probability.descriptor.shape_dimensions)
    claim_cache(forward_cache, scope)
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_backward_tensors(
        probability, forward_cache.logits_dtype, _finite_phase
    )
    _launch_backward(
        kernel_module,
        probability,
        class_index,
        loss_gradient,
        tensors,
    )
    logits_gradient = torch_backend.admit_contiguous_tensor(tensors.logits_gradient)
    support.require_fresh_outputs(
        (probability, class_index, loss_gradient),
        (logits_gradient,),
        "softmax_cross_entropy_backward",
    )
    return SoftmaxCrossEntropyBackwardResult(
        logits_gradient,
        loss_gradient.view_class,
    )


def _launch_class_validation(
    kernel_module: support.SoftmaxCrossEntropyKernelModule,
    class_index: TensorView,
    batch_size: int,
    output_width: int,
    class_index_flag: object,
) -> None:
    descriptor = class_index.descriptor
    kernel_module._clear_flag_kernel[(1,)](
        class_index_flag, enable_fp_fusion=STRICT_ENABLE_FP_FUSION
    )
    kernel_module._validate_class_index_kernel[(batch_size,)](
        torch_backend._kernel_storage_tensor(class_index),
        class_index_flag,
        output_width,
        descriptor.storage_offset_elements,
        descriptor.strides_elements[0],
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )
    support.require_class_indices(class_index_flag)


def _launch_forward(
    kernel_module: support.SoftmaxCrossEntropyKernelModule,
    logits: TensorView,
    class_index: TensorView,
    tensors: support.ForwardTensors,
) -> None:
    logits_descriptor = logits.descriptor
    class_descriptor = class_index.descriptor
    batch_size, output_width = logits_descriptor.shape_dimensions
    finite_phase = tensors.finite_phase
    with launch.typed_failures("softmax_cross_entropy_forward"):
        _launch_class_validation(
            kernel_module,
            class_index,
            batch_size,
            output_width,
            tensors.class_index_flag,
        )
        initialize_nonfinite_flag(kernel_module, tensors.nonfinite_flag, finite_phase)
        kernel_module._softmax_cross_entropy_forward_row_kernel[(batch_size,)](
            torch_backend._kernel_storage_tensor(logits),
            torch_backend._kernel_storage_tensor(class_index),
            tensors.softmax_probability,
            tensors.row_losses,
            tensors.nonfinite_flag,
            output_width,
            False,
            logits_descriptor.storage_offset_elements,
            logits_descriptor.strides_elements[0],
            logits_descriptor.strides_elements[1],
            class_descriptor.storage_offset_elements,
            class_descriptor.strides_elements[0],
            retain_probability=tensors.softmax_probability is not None,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        require_finite_or_defer(
            tensors.nonfinite_flag,
            finite_phase,
            "softmax_cross_entropy_forward",
        )
        kernel_module._softmax_cross_entropy_loss_finalize_kernel[(1,)](
            tensors.row_losses,
            tensors.loss,
            tensors.nonfinite_flag,
            batch_size,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        require_finite_or_defer(
            tensors.nonfinite_flag,
            finite_phase,
            "softmax_cross_entropy_forward",
        )


def _launch_backward(
    kernel_module: support.SoftmaxCrossEntropyKernelModule,
    probability: TensorView,
    class_index: TensorView,
    loss_gradient: TensorView,
    tensors: support.BackwardTensors,
) -> None:
    probability_descriptor = probability.descriptor
    class_descriptor = class_index.descriptor
    gradient_descriptor = loss_gradient.descriptor
    batch_size, output_width = probability_descriptor.shape_dimensions
    finite_phase = tensors.finite_phase
    with launch.typed_failures("softmax_cross_entropy_backward"):
        _launch_class_validation(
            kernel_module,
            class_index,
            batch_size,
            output_width,
            tensors.class_index_flag,
        )
        initialize_nonfinite_flag(kernel_module, tensors.nonfinite_flag, finite_phase)
        kernel_module._softmax_cross_entropy_backward_kernel[(batch_size * output_width,)](
            torch_backend._kernel_storage_tensor(probability),
            torch_backend._kernel_storage_tensor(class_index),
            torch_backend._kernel_storage_tensor(loss_gradient),
            tensors.logits_gradient,
            tensors.nonfinite_flag,
            batch_size,
            output_width,
            tensors.logits_dtype is ElementDataType.BF16,
            probability_descriptor.storage_offset_elements,
            probability_descriptor.strides_elements[0],
            probability_descriptor.strides_elements[1],
            class_descriptor.storage_offset_elements,
            class_descriptor.strides_elements[0],
            gradient_descriptor.storage_offset_elements,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        require_finite_or_defer(
            tensors.nonfinite_flag,
            finite_phase,
            "softmax_cross_entropy_backward",
        )
