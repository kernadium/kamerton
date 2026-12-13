"""Given/When/Then executable-device tests for project-owned Triton RMSNorm."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass
from kamerton_triton.kernels import (
    DIRECT_EXECUTION,
    KernelError,
    KernelErrorCode,
    KernelExecutionScope,
    rms_norm_backward,
    rms_norm_forward,
)
from tests.kernels.kernel_view_test_support import rank_one_view, rank_two_view, require_gpu
from tests.kernels.rms_norm.rms_norm_test_support import (
    assert_within_fp32_engine_envelope,
    canonical_backward,
    canonical_forward,
)

pytestmark = pytest.mark.rocm

_GENERATION = "2" * 64


def _scope(width: int) -> KernelExecutionScope:
    return KernelExecutionScope(f"awkward_width_{width}", _GENERATION)


def _values(width: int) -> tuple[list[list[float]], list[float], list[list[float]]]:
    residual = [
        [((row * width + column) % 41 - 20) / 11.0 for column in range(width)] for row in range(3)
    ]
    scale = [0.75 + (column % 7) / 16.0 for column in range(width)]
    gradient = [
        [((row * width + column) % 29 - 14) / 13.0 for column in range(width)] for row in range(3)
    ]
    return residual, scale, gradient


def _flatten(values: list[list[float]]) -> list[float]:
    return [value for row in values for value in row]


def _poison_padding(view: TensorView) -> None:
    """Poison only retained fixture storage outside its finite admitted logical view."""

    tensor = torch_backend.logical_tensor(view)
    if view.view_class is TensorViewClass.STRIDED_NONCONTIGUOUS:
        tensor.as_strided(tensor.shape, tensor.stride(), 1).fill_(float("nan"))
    elif view.view_class is TensorViewClass.OFFSET_CONTIGUOUS:
        tensor.as_strided((1,), (1,), 0).fill_(float("nan"))
    else:
        raise AssertionError("the selected RMS fixture has no excluded padding")
    assert torch.isfinite(tensor).all().item()


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected RMSNorm execution to fail")


@pytest.mark.parametrize(
    "width",
    (
        pytest.param(3, id="3"),
        pytest.param(65, id="65"),
        pytest.param(1023, id="last-column-before-row-tile"),
        pytest.param(1024, id="exact-row-tile"),
        pytest.param(1025, id="first-column-after-row-tile"),
        pytest.param(1031, id="1031"),
        pytest.param(2047, id="last-column-before-second-row-tile"),
        pytest.param(2049, id="first-column-after-second-row-tile"),
    ),
)
class WhenAwkwardWidthRmsNormExecutesOnTriton:
    def should_match_canonical_forward_with_shape_derived_fp32_tolerance(self, width: int) -> None:
        # Given: a tail width, a multi-warp width, or a width crossing the capped row tile
        device = require_gpu()
        residual_values, scale_values, _gradient_values = _values(width)
        residual = rank_two_view(
            _flatten(residual_values),
            (3, width),
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        scale = rank_one_view(
            scale_values,
            TensorViewClass.OFFSET_CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        expected, expected_mean, expected_inverse, _cache = canonical_forward(
            residual_values,
            scale_values,
            1.0e-4,
        )
        _poison_padding(residual)
        _poison_padding(scale)

        # When: the fixed shape-derived Triton row tree evaluates forward
        result = rms_norm_forward(residual, scale, 1.0e-4, _scope(width))

        # Then: every published value stays inside the fp32 engine envelope of canonical f64
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(result.normalized), expected, width
        )
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(result.mean_square), expected_mean, width
        )
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(result.inverse_root_mean_square),
            expected_inverse,
            width,
        )
        assert result.execution_disposition == DIRECT_EXECUTION
        assert result.materialization_record_count == 0
        assert result.residual_stream_view_class is TensorViewClass.STRIDED_NONCONTIGUOUS
        assert result.normalization_scale_view_class is TensorViewClass.OFFSET_CONTIGUOUS

    def should_match_canonical_backward_with_atomically_owned_reductions(self, width: int) -> None:
        # Given: matching forward state and a permuted result-gradient view at an awkward width
        device = require_gpu()
        residual_values, scale_values, gradient_values = _values(width)
        residual = rank_two_view(
            _flatten(residual_values),
            (3, width),
            TensorViewClass.OFFSET_CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        scale = rank_one_view(
            scale_values,
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        gradient = rank_two_view(
            _flatten(gradient_values),
            (3, width),
            TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
            dtype=torch.float32,
            device=device,
        )
        _normalized, _mean, _inverse, canonical_cache = canonical_forward(
            residual_values,
            scale_values,
            1.0e-4,
        )
        _poison_padding(residual)
        expected_input, expected_scale = canonical_backward(gradient_values, canonical_cache)
        scope = _scope(width)
        forward = rms_norm_forward(residual, scale, 1.0e-4, scope)

        # When: row-owned input gradients and atomics-free column-tiled scale gradients execute
        result = rms_norm_backward(forward.cache, gradient, scope)

        # Then: both fresh stores match canonical within their actual reduction extents
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(result.input_gradient), expected_input, width
        )
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(result.normalization_scale_gradient),
            expected_scale,
            3,
        )
        assert result.input_gradient.descriptor.element_dtype is ElementDataType.FP32
        assert result.normalization_scale_gradient.descriptor.element_dtype is ElementDataType.FP32
        assert (
            result.result_gradient_view_class is TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET
        )


class WhenBfloat16RmsNormExecutesOnTriton:
    def should_keep_statistics_and_parameter_gradient_in_fp32(self) -> None:
        # Given: exact powers of two whose small scale-gradient terms disappear under bf16 per-add
        device = require_gpu()
        batch_size = 128
        residual_values = [[0.5] for _batch_index in range(batch_size)]
        gradient_values = [[1.0]] + [[2.0**-8] for _batch_index in range(batch_size - 1)]
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        residual = rank_two_view(
            _flatten(residual_values),
            (batch_size, 1),
            contiguous,
            dtype=torch.bfloat16,
            device=device,
        )
        scale = rank_one_view([1.0], contiguous, dtype=torch.bfloat16, device=device)
        gradient = rank_two_view(
            _flatten(gradient_values),
            (batch_size, 1),
            contiguous,
            dtype=torch.bfloat16,
            device=device,
        )
        scope = KernelExecutionScope("bf16_accumulator", _GENERATION)

        # When: forward derives an exact unit inverse and backward reduces the gain gradient
        forward = rms_norm_forward(residual, scale, 0.75, scope)
        backward = rms_norm_backward(forward.cache, gradient, scope)
        observed = torch_backend.logical_tensor(backward.normalization_scale_gradient).item()
        bf16_per_add = torch.tensor(0.0, dtype=torch.bfloat16)
        for gradient_row in gradient_values:
            contribution = torch.tensor(0.5 * gradient_row[0], dtype=torch.bfloat16)
            bf16_per_add = (bf16_per_add + contribution).to(torch.bfloat16)

        # Then: fp32 reduction/store retains all exact terms while a narrowed accumulator does not
        assert forward.normalized.descriptor.element_dtype is ElementDataType.BF16
        assert forward.mean_square.descriptor.element_dtype is ElementDataType.FP32
        assert forward.inverse_root_mean_square.descriptor.element_dtype is ElementDataType.FP32
        assert backward.input_gradient.descriptor.element_dtype is ElementDataType.BF16
        assert (
            backward.normalization_scale_gradient.descriptor.element_dtype is ElementDataType.FP32
        )
        assert observed == 0.748046875
        assert observed != float(bf16_per_add.item())

    def should_round_only_published_activations_to_bfloat16(self) -> None:
        # Given: exact bf16 operands with fp32 mean-square and inverse-root results
        device = require_gpu()
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        residual = rank_two_view(
            [3.0, 4.0],
            (1, 2),
            contiguous,
            dtype=torch.bfloat16,
            device=device,
        )
        scale = rank_one_view([1.0, 1.0], contiguous, dtype=torch.bfloat16, device=device)

        # When: RMSNorm evaluates fp32 statistics and its declared activation store
        result = rms_norm_forward(
            residual,
            scale,
            3.5,
            KernelExecutionScope("bf16_store", _GENERATION),
        )

        # Then: only normalized activation payloads use bf16 RNE
        assert torch_backend.logical_tensor(result.mean_square).dtype == torch.float32
        assert torch_backend.logical_tensor(result.inverse_root_mean_square).dtype == torch.float32
        assert torch_backend.logical_tensor(result.normalized).view(torch.uint16).tolist() == [
            [0x3F40, 0x3F80]
        ]
        assert (
            torch_backend.logical_tensor(result.mean_square).view(torch.uint32).item() == 0x41480000
        )
        assert (
            torch_backend.logical_tensor(result.inverse_root_mean_square).view(torch.uint32).item()
            == 0x3E800000
        )


class WhenStrictRmsNormEncountersAdversarialValues:
    def should_repeat_exactly_for_one_fixed_awkward_width_route(self) -> None:
        # Given: identical fp32 operands for two independent forward invocation authorities
        device = require_gpu()
        width = 65
        residual_values, scale_values, _gradient_values = _values(width)
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        residual = rank_two_view(
            _flatten(residual_values),
            (3, width),
            contiguous,
            dtype=torch.float32,
            device=device,
        )
        scale = rank_one_view(scale_values, contiguous, dtype=torch.float32, device=device)

        # When: the same shape-selected atomics-free numerical route executes twice
        first = rms_norm_forward(
            residual, scale, 1.0e-4, KernelExecutionScope("repeat_first", _GENERATION)
        ).normalized
        second = rms_norm_forward(
            residual, scale, 1.0e-4, KernelExecutionScope("repeat_second", _GENERATION)
        ).normalized

        # Then: strict execution reproduces its own exact fp32 payloads
        assert torch.equal(
            torch_backend.logical_tensor(first).view(torch.uint32),
            torch_backend.logical_tensor(second).view(torch.uint32),
        )

    def should_refuse_nonfinite_derived_statistics_without_publication(self) -> None:
        # Given: finite fp32 operands whose square plus epsilon overflows the fp32 statistic route
        device = require_gpu()
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        residual = rank_two_view(
            [1.5e19],
            (1, 1),
            contiguous,
            dtype=torch.float32,
            device=device,
        )
        scale = rank_one_view([1.0], contiguous, dtype=torch.float32, device=device)

        # When: forward completes only its private device stores
        error = _capture_kernel_error(
            lambda: rms_norm_forward(
                residual,
                scale,
                2.0e38,
                KernelExecutionScope("overflow", _GENERATION),
            )
        )

        # Then: nonfinite refusal occurs before a result becomes observable
        assert error.code is KernelErrorCode.NONFINITE

    def should_match_canonical_and_repeat_exactly_on_two_stage_scale_gradient(self) -> None:
        # Given: a large batch >= 256 that activates the deterministic 16-split scale gradient
        device = require_gpu()
        batch_size, width = 512, 65
        residual_values = [
            [((row * width + col) % 41 - 20) / 11.0 for col in range(width)]
            for row in range(batch_size)
        ]
        scale_values = [0.75 + (col % 7) / 16.0 for col in range(width)]
        gradient_values = [
            [((row * width + col) % 29 - 14) / 13.0 for col in range(width)]
            for row in range(batch_size)
        ]
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        residual = rank_two_view(
            _flatten(residual_values),
            (batch_size, width),
            contiguous,
            dtype=torch.float32,
            device=device,
        )
        scale = rank_one_view(scale_values, contiguous, dtype=torch.float32, device=device)
        gradient = rank_two_view(
            _flatten(gradient_values),
            (batch_size, width),
            contiguous,
            dtype=torch.float32,
            device=device,
        )
        _norm, _mean, _inv, canonical_cache = canonical_forward(
            residual_values, scale_values, 1.0e-4
        )
        expected_input, expected_scale = canonical_backward(gradient_values, canonical_cache)

        # When: two independent forward+backward evaluations run on the 16-split path
        scope_one = KernelExecutionScope("split_scale_one", _GENERATION)
        fwd_one = rms_norm_forward(residual, scale, 1.0e-4, scope_one)
        bwd_one = rms_norm_backward(fwd_one.cache, gradient, scope_one)
        scope_two = KernelExecutionScope("split_scale_two", _GENERATION)
        fwd_two = rms_norm_forward(residual, scale, 1.0e-4, scope_two)
        bwd_two = rms_norm_backward(fwd_two.cache, gradient, scope_two)

        # Then: both outputs stay inside the fp32 envelope and repeat bit-for-bit
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(bwd_one.input_gradient), expected_input, width
        )
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(bwd_one.normalization_scale_gradient),
            expected_scale,
            batch_size,
        )
        assert torch.equal(
            torch_backend.logical_tensor(bwd_one.normalization_scale_gradient).view(torch.uint32),
            torch_backend.logical_tensor(bwd_two.normalization_scale_gradient).view(torch.uint32),
        )
