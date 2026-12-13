"""Given/When/Then device KAT: strict dot-product kernels publish uncontracted words.

Every python_triton launch passes enable_fp_fusion=False
(tests/kernels/contraction/test_contraction_policy_contract.py). This KAT proves the executed route:
the derived two-term arguments of tests/kernels/contraction/contraction_kat_test_support.py publish
0x00000000 without contraction and 0x33800000 with it (host proof:
tests/kernels/contraction/test_contraction_kat_contract.py). Each fp32 product reduction that
multiplies and accumulates (matrix multiplication, dense forward, dense input and weight gradients)
must publish the uncontracted word. It requires an executable device and skips honestly otherwise.
"""

from __future__ import annotations

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView, TensorViewClass
from kamerton_triton.kernels import dense_backward, dense_forward, matrix_multiplication
from tests.kernels.contraction.contraction_kat_test_support import LEFT, RIGHT, UNCONTRACTED_WORD
from tests.kernels.kernel_view_test_support import rank_one_view, rank_two_view, require_gpu

pytestmark = pytest.mark.rocm

_CONTIGUOUS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR


def _view(values: tuple[float, ...], shape: tuple[int, int], device: torch.device) -> TensorView:
    return rank_two_view(list(values), shape, _CONTIGUOUS, dtype=torch.float32, device=device)


def _words(view: TensorView) -> list[int]:
    tensor = torch_backend.logical_tensor(view).detach().cpu().contiguous()
    return [int(value) for value in tensor.view(torch.uint32).flatten().tolist()]


class WhenStrictDotProductKernelsMeetContractionSensitiveArguments:
    def should_publish_the_uncontracted_matrix_multiplication_word(self) -> None:
        # Given: [1,2] x [2,1] operands carrying the derived arguments
        device = require_gpu()
        left, right = _view(LEFT, (1, 2), device), _view(RIGHT, (2, 1), device)

        # When: the fp32 product kernel accumulates both products
        result = matrix_multiplication(left, right).result

        # Then: no product was fused into its accumulation
        assert _words(result) == [UNCONTRACTED_WORD]

    def should_publish_the_uncontracted_dense_forward_word(self) -> None:
        # Given: one input row, one weight row and a zero bias
        device = require_gpu()
        bias = rank_one_view([0.0], _CONTIGUOUS, dtype=torch.float32, device=device)

        # When: dense forward adds the zero bias to the accumulated product before its one store
        result = dense_forward(_view(LEFT, (1, 2), device), _view(RIGHT, (1, 2), device), bias)

        # Then: the matrix product and the bias add are both uncontracted
        assert _words(result.result) == [UNCONTRACTED_WORD]

    def should_publish_uncontracted_dense_input_and_weight_gradient_words(self) -> None:
        # Given: an output-width reduction for the input gradient, a batch one for the weight
        device = require_gpu()
        one = _view((1.0,), (1, 1), device)

        # When: dense backward reduces each two-term product sum
        across_outputs = dense_backward(
            one, _view(RIGHT, (2, 1), device), _view(LEFT, (1, 2), device)
        )
        across_batch = dense_backward(
            _view(RIGHT, (2, 1), device), one, _view(LEFT, (2, 1), device)
        )

        # Then: both reductions publish the uncontracted word
        assert _words(across_outputs.input_gradient) == [UNCONTRACTED_WORD]
        assert _words(across_batch.weight_gradient) == [UNCONTRACTED_WORD]
