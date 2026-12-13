"""Live ROCm subnormal flush and preservation probes for Triton matrix multiplication."""

from __future__ import annotations

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.kernels import matrix_multiplication
from tests.kernels.kernel_view_test_support import logical_bits, require_gpu

pytestmark = pytest.mark.rocm


def _rank_two_from_bits(
    word: int,
    *,
    unsigned_dtype: torch.dtype,
    value_dtype: torch.dtype,
    device: torch.device,
) -> TensorView:
    tensor = torch.tensor([[word]], dtype=unsigned_dtype, device=device).view(value_dtype)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(2))


class WhenTritonBfloat16MatrixRouteFlushesSubnormals:
    @pytest.mark.parametrize(
        ("left_word", "right_word", "expected_word"),
        (
            pytest.param(0x0001, 0x3F80, 0x0000, id="positive-subnormal-times-one"),
            pytest.param(0x8001, 0x3F80, 0x0000, id="negative-subnormal-times-one"),
            pytest.param(0x0080, 0x3F00, 0x0000, id="min-normal-times-half"),
            pytest.param(0x0001, 0x4300, 0x0000, id="positive-subnormal-times-128-daz"),
            pytest.param(0x8001, 0x4300, 0x0000, id="negative-subnormal-times-128-daz"),
            pytest.param(0x0080, 0x3F80, 0x0080, id="min-normal-times-one-preserved"),
        ),
    )
    def should_flush_bfloat16_subnormals_to_positive_zero_and_preserve_min_normal(
        self, left_word: int, right_word: int, expected_word: int
    ) -> None:
        # Given: raw uint16 words uploaded directly to the GPU and reinterpreted as BF16
        # without any host floating-point conversion.
        device = require_gpu()
        left = _rank_two_from_bits(
            left_word, unsigned_dtype=torch.uint16, value_dtype=torch.bfloat16, device=device
        )
        right = _rank_two_from_bits(
            right_word, unsigned_dtype=torch.uint16, value_dtype=torch.bfloat16, device=device
        )
        assert logical_bits(left) == [left_word]
        assert logical_bits(right) == [right_word]

        # When: the Triton BF16 matrix route executes on the physical ROCm GPU.
        execution = matrix_multiplication(left, right)

        # Then: subnormal inputs (including x128 whose exact product is normal 0x0080) and
        # underflowing products flush to +0 (0x0000) while min normal times one survives (0x0080).
        assert logical_bits(execution.result) == [expected_word]

    @pytest.mark.parametrize(
        ("left_word", "right_word", "expected_word"),
        (
            pytest.param(0x00000001, 0x3F800000, 0x00000001, id="positive-subnormal-times-one"),
            pytest.param(0x80000001, 0x3F800000, 0x80000001, id="negative-subnormal-times-one"),
            pytest.param(0x00800000, 0x3F000000, 0x00400000, id="min-normal-times-half"),
            pytest.param(0x00000001, 0x4B000000, 0x00800000, id="positive-subnormal-times-2p23"),
            pytest.param(0x80000001, 0x4B000000, 0x80800000, id="negative-subnormal-times-2p23"),
            pytest.param(0x00800000, 0x3F800000, 0x00800000, id="min-normal-times-one"),
        ),
    )
    def should_preserve_fp32_subnormal_products_as_a_negative_control(
        self, left_word: int, right_word: int, expected_word: int
    ) -> None:
        # Given: raw uint32 words uploaded directly to the GPU and reinterpreted as FP32.
        device = require_gpu()
        left = _rank_two_from_bits(
            left_word, unsigned_dtype=torch.uint32, value_dtype=torch.float32, device=device
        )
        right = _rank_two_from_bits(
            right_word, unsigned_dtype=torch.uint32, value_dtype=torch.float32, device=device
        )
        assert logical_bits(left) == [left_word]
        assert logical_bits(right) == [right_word]

        # When: the Triton FP32 matrix route executes on the physical ROCm GPU.
        execution = matrix_multiplication(left, right)

        # Then: FP32 preserves every subnormal bit pattern, sign bit, and scaled normal product.
        assert logical_bits(execution.result) == [expected_word]
