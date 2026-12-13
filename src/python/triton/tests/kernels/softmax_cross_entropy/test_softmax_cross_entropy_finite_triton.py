"""Given/When/Then finite-admission and scalar-edge GPU tests for Triton softmax loss."""

from __future__ import annotations

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorViewClass
from kamerton_triton.kernels import (
    KernelErrorCode,
    KernelExecutionScope,
    softmax_cross_entropy_backward,
    softmax_cross_entropy_forward,
)
from tests.kernels.kernel_view_test_support import rank_one_view, rank_two_view, require_gpu
from tests.kernels.softmax_cross_entropy.softmax_cross_entropy_test_support import (
    GENERATION,
    capture_kernel_error,
    flatten_rows,
    generated_logits,
    offset_scalar,
)

pytestmark = pytest.mark.rocm

_CONTIGUOUS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR


def _scope(name: str) -> KernelExecutionScope:
    return KernelExecutionScope(name, GENERATION)


class WhenSoftmaxCrossEntropyExercisesExactMeanAndScalarEdges:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    def should_apply_batch_mean_before_arbitrary_upstream_scaling(
        self,
        dtype: torch.dtype,
    ) -> None:
        # Given: two uniform rows, opposing targets, and an exact positive scalar gradient
        device = require_gpu()
        logits = rank_two_view(
            [0.0, 0.0, 0.0, 0.0],
            (2, 2),
            _CONTIGUOUS,
            dtype=dtype,
            device=device,
        )
        class_index = rank_one_view(
            [0.0, 1.0],
            _CONTIGUOUS,
            dtype=torch.uint32,
            device=device,
        )
        execution_scope = _scope(f"softmax_uniform_{dtype}")

        # When: the batch-mean derivative is scaled by three
        forward = softmax_cross_entropy_forward(logits, class_index, execution_scope)
        backward = softmax_cross_entropy_backward(
            forward.cache,
            offset_scalar(3.0, device=device),
            execution_scope,
        )

        # Then: probability storage and subtract/divide/multiply/store order are exact
        assert torch.equal(
            torch_backend.logical_tensor(forward.softmax_probability).to(torch.float32),
            torch.full((2, 2), 0.5, dtype=torch.float32, device=device),
        )
        assert torch.equal(
            torch_backend.logical_tensor(backward.logits_gradient).to(torch.float32),
            torch.tensor(
                [[-0.75, 0.75], [0.75, -0.75]],
                dtype=torch.float32,
                device=device,
            ),
        )

    @pytest.mark.parametrize(
        ("dtype", "minimum_subnormal"),
        [
            pytest.param(torch.float32, 2**-149, id="fp32"),
            pytest.param(torch.bfloat16, 2**-133, id="bf16"),
        ],
    )
    def should_preserve_a_finite_subnormal_upstream_gradient(
        self,
        dtype: torch.dtype,
        minimum_subnormal: float,
    ) -> None:
        # Given: exact unit/zero probabilities and the destination's least subnormal scalar
        device = require_gpu()
        logits = rank_two_view(
            [0.0, -1000.0],
            (1, 2),
            _CONTIGUOUS,
            dtype=dtype,
            device=device,
        )
        class_index = rank_one_view(
            [1.0],
            _CONTIGUOUS,
            dtype=torch.uint32,
            device=device,
        )
        execution_scope = _scope(f"softmax_subnormal_{dtype}")
        forward = softmax_cross_entropy_forward(logits, class_index, execution_scope)

        # When: backward multiplies exact plus/minus one by the finite subnormal upstream
        backward = softmax_cross_entropy_backward(
            forward.cache,
            offset_scalar(minimum_subnormal, device=device),
            execution_scope,
        )

        # Then: strict execution preserves both subnormal signs instead of flushing them
        observed = torch_backend.logical_tensor(backward.logits_gradient).to(torch.float32)
        assert float(observed[0, 0].item()) == minimum_subnormal
        assert float(observed[0, 1].item()) == -minimum_subnormal

    def should_accept_zero_upstream_and_store_only_zero_gradients(self) -> None:
        # Given: a finite nonuniform forward result and exact positive zero upstream
        device = require_gpu()
        logits = rank_two_view(
            [2.0, -1.0, 0.5],
            (1, 3),
            _CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        class_index = rank_one_view(
            [2.0],
            _CONTIGUOUS,
            dtype=torch.uint32,
            device=device,
        )
        execution_scope = _scope("softmax_zero_upstream")
        forward = softmax_cross_entropy_forward(logits, class_index, execution_scope)

        # When: the valid zero scalar scales every mean gradient
        backward = softmax_cross_entropy_backward(
            forward.cache,
            offset_scalar(0.0, device=device),
            execution_scope,
        )

        # Then: no value is nonzero or nonfinite
        observed = torch_backend.logical_tensor(backward.logits_gradient)
        assert torch.count_nonzero(observed).item() == 0
        assert torch.isfinite(observed).all().item()


class WhenStrictSoftmaxCrossEntropyObservesInvalidState:
    @pytest.mark.parametrize(
        ("logits_values", "selected_class"),
        [
            pytest.param([float("nan"), 0.0], 0, id="nan_input"),
            pytest.param([float("inf"), 0.0], 0, id="infinite_input"),
            pytest.param([3.4028235e38, -3.4028235e38], 1, id="finite_loss_overflow"),
        ],
    )
    def should_refuse_forward_without_publishing_outputs(
        self,
        logits_values: list[float],
        selected_class: int,
    ) -> None:
        # Given: a nonfinite input or finite values whose selected loss overflows fp32
        device = require_gpu()
        logits = rank_two_view(
            logits_values,
            (1, 2),
            _CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        class_index = rank_one_view(
            [float(selected_class)],
            _CONTIGUOUS,
            dtype=torch.uint32,
            device=device,
        )

        # When: the private row kernel reaches its aggregate strict barrier
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_forward(
                logits,
                class_index,
                _scope("softmax_nonfinite_forward"),
            )
        )

        # Then: only the typed strict refusal escapes
        assert error.code is KernelErrorCode.NONFINITE

    def should_refuse_an_out_of_range_target_before_floating_numerics(self) -> None:
        # Given: a target exactly equal to the two-class output width
        device = require_gpu()
        logits = rank_two_view(
            [1.0, 2.0],
            (1, 2),
            _CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        class_index = rank_one_view(
            [2.0],
            _CONTIGUOUS,
            dtype=torch.uint32,
            device=device,
        )

        # When: the dedicated integer target preflight executes
        error = capture_kernel_error(
            lambda: softmax_cross_entropy_forward(
                logits,
                class_index,
                _scope("softmax_invalid_target"),
            )
        )

        # Then: the target-specific error remains distinct from numerical failure
        assert error.code is KernelErrorCode.CLASS_INDEX_OUT_OF_RANGE

    @pytest.mark.parametrize(
        "route", ["nonfinite_upstream", "bf16_store_overflow"], ids=["nonfinite", "bf16_overflow"]
    )
    def should_refuse_backward_and_consume_the_claimed_cache(self, route: str) -> None:
        # Given: a finite forward cache and a scalar route invalid during private execution
        device = require_gpu()
        dtype = torch.bfloat16 if route == "bf16_store_overflow" else torch.float32
        logits = rank_two_view(
            [0.0, -100.0],
            (1, 2),
            _CONTIGUOUS,
            dtype=dtype,
            device=device,
        )
        class_index = rank_one_view(
            [1.0],
            _CONTIGUOUS,
            dtype=torch.uint32,
            device=device,
        )
        execution_scope = _scope(f"softmax_backward_{route}")
        forward = softmax_cross_entropy_forward(logits, class_index, execution_scope)
        loss_gradient = float("inf") if route == "nonfinite_upstream" else 3.4028235e38

        # When: strict backward fails and replay tries the same one-use cache
        strict_error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(
                forward.cache,
                offset_scalar(loss_gradient, device=device),
                execution_scope,
            )
        )
        replay_error = capture_kernel_error(
            lambda: softmax_cross_entropy_backward(
                forward.cache,
                offset_scalar(1.0, device=device),
                execution_scope,
            )
        )

        # Then: nonfinite inputs and overflowing stores publish nothing and cannot replay
        assert strict_error.code is KernelErrorCode.NONFINITE
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
class WhenTheSameSoftmaxReductionGeometryIsRepeated:
    def should_store_identical_forward_and_backward_bits(self, dtype: torch.dtype) -> None:
        # Given: two identical logical invocations with one fixed ascending reduction order
        device = require_gpu()
        output_width = 65
        logits_values = generated_logits(2, output_width)
        logits = rank_two_view(
            flatten_rows(logits_values),
            (2, output_width),
            _CONTIGUOUS,
            dtype=dtype,
            device=device,
        )
        class_index = rank_one_view(
            [3.0, 64.0],
            _CONTIGUOUS,
            dtype=torch.uint32,
            device=device,
        )
        first_scope = _scope(f"softmax_repeat_first_{dtype}")
        second_scope = _scope(f"softmax_repeat_second_{dtype}")

        # When: independent forward and backward invocations repeat the same route
        first = softmax_cross_entropy_forward(logits, class_index, first_scope)
        second = softmax_cross_entropy_forward(logits, class_index, second_scope)
        first_backward = softmax_cross_entropy_backward(
            first.cache,
            offset_scalar(-1.25, device=device),
            first_scope,
        )
        second_backward = softmax_cross_entropy_backward(
            second.cache,
            offset_scalar(-1.25, device=device),
            second_scope,
        )
        unsigned_dtype = torch.uint16 if dtype is torch.bfloat16 else torch.uint32

        # Then: scheduling cannot change any stored loss, probability, or gradient bit
        assert torch.equal(
            torch_backend.logical_tensor(first.loss).view(torch.uint32),
            torch_backend.logical_tensor(second.loss).view(torch.uint32),
        )
        assert torch.equal(
            torch_backend.logical_tensor(first.softmax_probability).view(torch.uint32),
            torch_backend.logical_tensor(second.softmax_probability).view(torch.uint32),
        )
        assert torch.equal(
            torch_backend.logical_tensor(first_backward.logits_gradient).view(unsigned_dtype),
            torch_backend.logical_tensor(second_backward.logits_gradient).view(unsigned_dtype),
        )
