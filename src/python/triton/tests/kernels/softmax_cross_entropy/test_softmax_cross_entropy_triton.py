"""Given/When/Then executable-device tests for Triton softmax cross entropy."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from kamerton_python_test_support.softmax_reference import (
    binary32_ulp_distance,
    binary64_softmax_cross_entropy_reference,
)

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass
from kamerton_triton.kernels import (
    DIRECT_EXECUTION,
    KernelExecutionScope,
    SoftmaxCrossEntropyForwardResult,
    softmax_cross_entropy_backward,
    softmax_cross_entropy_forward,
)
from tests.kernels.kernel_view_test_support import rank_one_view, rank_two_view, require_gpu
from tests.kernels.softmax_cross_entropy.softmax_cross_entropy_test_support import (
    GENERATION,
    flatten_rows,
    generated_logits,
    offset_scalar,
    scalar_backward_reference,
    scalar_forward_reference,
)

pytestmark = pytest.mark.rocm

_CONTIGUOUS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
_RANK_ONE_VIEW_CLASSES = (
    _CONTIGUOUS,
    TensorViewClass.OFFSET_CONTIGUOUS,
    TensorViewClass.STRIDED_NONCONTIGUOUS,
)


def _scope(name: str) -> KernelExecutionScope:
    return KernelExecutionScope(name, GENERATION)


def _assert_engine_close(
    actual: TensorView,
    expected: list[list[float]],
    output_width: int,
    *,
    use_bfloat16_storage: bool,
) -> None:
    observed = torch_backend.logical_tensor(actual).detach().cpu().to(torch.float32)
    reference = torch.tensor(expected, dtype=torch.float32)
    # Provenance derived from TOL-001: the width factor covers the stable ascending fp32
    # denominator chain; the mixed-mode term allows one declared bf16 destination rounding.
    fp32_unit_roundoff = torch.finfo(torch.float32).eps / 2.0
    store_unit_roundoff = torch.finfo(torch.bfloat16).eps / 2.0 if use_bfloat16_storage else 0.0
    relative_limit = (8.0 * output_width + 32.0) * fp32_unit_roundoff
    relative_limit += store_unit_roundoff
    absolute_limit = (8.0 * output_width + 32.0) * fp32_unit_roundoff
    torch.testing.assert_close(
        observed,
        reference,
        rtol=relative_limit,
        atol=absolute_limit,
    )


def _assert_loss_close(actual: TensorView, expected: float, operation_count: int) -> None:
    observed = float(torch_backend.logical_tensor(actual).item())
    fp32_unit_roundoff = torch.finfo(torch.float32).eps / 2.0
    scale = max(abs(expected), 1.0)
    limit = (8.0 * operation_count + 32.0) * fp32_unit_roundoff * scale
    assert abs(observed - expected) <= limit, (observed, expected, limit)


@pytest.mark.parametrize("output_width", [3, 65, 1031], ids=["width3", "width65", "width1031"])
@pytest.mark.parametrize(
    ("dtype", "use_bfloat16_storage"),
    [
        pytest.param(torch.float32, False, id="fp32"),
        pytest.param(torch.bfloat16, True, id="bf16"),
    ],
)
class WhenAwkwardWidthSoftmaxCrossEntropyExecutesOnTriton:
    def should_match_independent_scalar_forward_and_backward(
        self,
        output_width: int,
        dtype: torch.dtype,
        use_bfloat16_storage: bool,
    ) -> None:
        # Given: two awkward-width rows and an independent operation-ordered reference
        device = require_gpu()
        batch_size = 2
        logits_values = generated_logits(batch_size, output_width)
        class_indices = [output_width // 3, output_width - 1]
        logits = rank_two_view(
            flatten_rows(logits_values),
            (batch_size, output_width),
            _CONTIGUOUS,
            dtype=dtype,
            device=device,
        )
        class_index = rank_one_view(
            [float(value) for value in class_indices],
            _CONTIGUOUS,
            dtype=torch.uint32,
            device=device,
        )
        loss_gradient_value = -0.75
        expected_loss, expected_probability = scalar_forward_reference(
            logits_values,
            class_indices,
            use_bfloat16_storage=use_bfloat16_storage,
        )
        expected_gradient = scalar_backward_reference(
            expected_probability,
            class_indices,
            loss_gradient_value,
            use_bfloat16_storage=use_bfloat16_storage,
        )
        execution_scope = _scope(f"softmax_awkward_{dtype}_{output_width}")

        # When: stable row reductions, ordered batch mean, and reverse kernel execute
        forward = softmax_cross_entropy_forward(logits, class_index, execution_scope)
        backward = softmax_cross_entropy_backward(
            forward.cache,
            offset_scalar(loss_gradient_value, device=device),
            execution_scope,
        )

        # Then: fp32 accumulation and declared fp32-or-bf16 stores match the scalar route
        _assert_loss_close(forward.loss, expected_loss, batch_size * output_width)
        _assert_engine_close(
            forward.softmax_probability,
            expected_probability,
            output_width,
            use_bfloat16_storage=False,
        )
        _assert_engine_close(
            backward.logits_gradient,
            expected_gradient,
            1,
            use_bfloat16_storage=use_bfloat16_storage,
        )
        expected_dtype = ElementDataType.BF16 if use_bfloat16_storage else ElementDataType.FP32
        assert forward.loss.descriptor.element_dtype is ElementDataType.FP32
        assert forward.softmax_probability.descriptor.element_dtype is ElementDataType.FP32
        assert torch_backend.logical_tensor(forward.softmax_probability).dtype == torch.float32
        assert backward.logits_gradient.descriptor.element_dtype is expected_dtype


@pytest.mark.parametrize(
    ("logits_view_class", "class_index_view_class"),
    [
        pytest.param(_CONTIGUOUS, _CONTIGUOUS, id="logits_contiguous"),
        pytest.param(
            TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET, _CONTIGUOUS, id="logits_permuted"
        ),
        pytest.param(TensorViewClass.OFFSET_CONTIGUOUS, _CONTIGUOUS, id="logits_offset"),
        pytest.param(TensorViewClass.STRIDED_NONCONTIGUOUS, _CONTIGUOUS, id="logits_strided"),
        pytest.param(
            TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
            TensorViewClass.OFFSET_CONTIGUOUS,
            id="class_index_offset",
        ),
        pytest.param(
            TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            id="class_index_strided",
        ),
    ],
)
class WhenSoftmaxCrossEntropyReceivesEachRepresentableLayout:
    def should_address_both_roles_without_materialization(
        self,
        logits_view_class: TensorViewClass,
        class_index_view_class: TensorViewClass,
    ) -> None:
        # Given: logical operands represented by the selected direct layout classes
        device = require_gpu()
        logits_values = [[2.0, -1.0, 0.5], [-0.25, 1.5, -2.0]]
        class_indices = [0, 2]
        logits = rank_two_view(
            flatten_rows(logits_values),
            (2, 3),
            logits_view_class,
            dtype=torch.float32,
            device=device,
        )
        class_index = rank_one_view(
            [float(value) for value in class_indices],
            class_index_view_class,
            dtype=torch.uint32,
            device=device,
        )
        expected_loss, expected_probability = scalar_forward_reference(
            logits_values,
            class_indices,
            use_bfloat16_storage=False,
        )
        execution_scope = _scope(
            f"softmax_layout_{logits_view_class.value}_{class_index_view_class.value}"
        )

        # When: forward and backward use descriptor-derived source addresses
        forward = softmax_cross_entropy_forward(logits, class_index, execution_scope)
        backward = softmax_cross_entropy_backward(
            forward.cache,
            offset_scalar(1.25, device=device),
            execution_scope,
        )

        # Then: layout observations remain exact and every result owns canonical storage
        _assert_loss_close(forward.loss, expected_loss, 6)
        _assert_engine_close(
            forward.softmax_probability,
            expected_probability,
            3,
            use_bfloat16_storage=False,
        )
        assert forward.logits_view_class is logits_view_class
        assert forward.class_index_view_class is class_index_view_class
        assert forward.execution_disposition == DIRECT_EXECUTION
        assert forward.materialization_record_count == 0
        assert backward.loss_gradient_view_class is TensorViewClass.OFFSET_CONTIGUOUS
        assert backward.logits_gradient.view_class is _CONTIGUOUS
        identities = {
            forward.loss.descriptor.storage_identity,
            forward.softmax_probability.descriptor.storage_identity,
            backward.logits_gradient.descriptor.storage_identity,
        }
        assert len(identities) == 3


def _run_softmax_forward_on_gpu(
    rows: np.ndarray,
    targets: np.ndarray,
    scope: KernelExecutionScope,
    device: torch.device,
) -> SoftmaxCrossEntropyForwardResult:
    return softmax_cross_entropy_forward(
        rank_two_view(
            flatten_rows(rows.tolist()),
            (int(rows.shape[0]), int(rows.shape[1])),
            _CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        ),
        rank_one_view(
            [float(target) for target in targets],
            _CONTIGUOUS,
            dtype=torch.uint32,
            device=device,
        ),
        scope,
    )


class WhenSoftmaxCrossEntropyEvaluatesNearZeroNonMaximumSums:
    def should_avoid_binary32_log_cancellation_and_keep_tied_maxima_symmetric(self) -> None:
        # Given: confident, ultra-confident, and tied-maximum four-column rows
        device = require_gpu()
        props = torch.cuda.get_device_properties(device)
        print(
            f"TRITON_DEVICE device={device} name={props.name} "
            f"arch={getattr(props, 'gcnArchName', 'unknown')}"
        )
        confident_rows = np.asarray([[10.0, 2.0, 1.0, 0.0]], dtype=np.float32)
        ultra_confident_rows = np.asarray([[18.0, 0.0, -1.0, -2.0]], dtype=np.float32)
        mixed_rows = np.asarray(
            [[10.0, 2.0, 1.0, 0.0], [1000.0, 1000.0, 995.0, 990.0]], dtype=np.float32
        )
        single_target = np.asarray([0], dtype=np.uint32)
        mixed_targets = np.asarray([0, 1], dtype=np.uint32)
        expected_confident, _, _ = binary64_softmax_cross_entropy_reference(
            confident_rows, single_target
        )
        expected_ultra, _, _ = binary64_softmax_cross_entropy_reference(
            ultra_confident_rows, single_target
        )
        expected_mixed, expected_probs, expected_grads = binary64_softmax_cross_entropy_reference(
            mixed_rows, mixed_targets
        )

        # When: Triton evaluates forward loss, probabilities, and unit-upstream backward
        confident_forward = _run_softmax_forward_on_gpu(
            confident_rows, single_target, _scope("softmax_log1p_confident"), device
        )
        ultra_forward = _run_softmax_forward_on_gpu(
            ultra_confident_rows, single_target, _scope("softmax_log1p_ultra"), device
        )
        mixed_scope = _scope("softmax_log1p_mixed")
        mixed_forward = _run_softmax_forward_on_gpu(mixed_rows, mixed_targets, mixed_scope, device)
        mixed_backward = softmax_cross_entropy_backward(
            mixed_forward.cache,
            offset_scalar(1.0, device=device),
            mixed_scope,
        )

        # Then: with Cody-Waite _accurate_exp_nonpositive (<= 1 ULP across [-104, 0]) and
        # compensated binary32 log1p, every loss stays within derived <= 3 ULP of binary64
        # (1 ULP exp + 1 ULP 3-term sum + 1 ULP log1p; / B exact for B in {1, 2}), probabilities
        # stay within <= 3 ULP with bit-identical tied maxima, non-canceling gradients stay within
        # <= 3 ULP, and stored-probability (p_0 - 1)/B on confident row 0 stays within the derived
        # <= 2^-24 absolute rounding envelope of binary32 probability storage near 1.0.
        confident_loss = float(torch_backend.logical_tensor(confident_forward.loss).item())
        ultra_loss = float(torch_backend.logical_tensor(ultra_forward.loss).item())
        mixed_loss = float(torch_backend.logical_tensor(mixed_forward.loss).item())
        assert confident_loss > 0.0
        assert ultra_loss > 0.0
        assert binary32_ulp_distance(np.float32(confident_loss), expected_confident) <= 3
        assert binary32_ulp_distance(np.float32(ultra_loss), expected_ultra) <= 3
        assert binary32_ulp_distance(np.float32(mixed_loss), expected_mixed) <= 3
        observed_probs = torch_backend.logical_tensor(mixed_forward.softmax_probability).cpu()
        prob_bits = observed_probs.view(torch.uint32)
        assert int(prob_bits[1, 0].item()) == int(prob_bits[1, 1].item())
        prob_array = observed_probs.numpy().astype(np.float32)
        assert all(
            binary32_ulp_distance(actual, expected) <= 3
            for actual, expected in zip(prob_array.flat, expected_probs.flat, strict=True)
        )
        observed_grads = (
            torch_backend.logical_tensor(mixed_backward.logits_gradient)
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        for row_idx in range(2):
            for col_idx in range(4):
                actual_grad = observed_grads[row_idx, col_idx]
                expected_grad = expected_grads[row_idx, col_idx]
                if row_idx == 0 and col_idx == 0:
                    assert abs(float(actual_grad) - float(expected_grad)) <= 2.0**-24
                else:
                    assert binary32_ulp_distance(actual_grad, expected_grad) <= 3
