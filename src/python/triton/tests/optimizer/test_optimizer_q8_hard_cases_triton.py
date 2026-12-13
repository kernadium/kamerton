"""The shipped q8 encode and decode kernels on the shared hard cases, on the GPU.

The same 24 blocks as every other Python engine: subnormal and near-smallest-normal blocks,
recorded near-ties and decodes whose products are subnormal, judged by the canonical codec.
"""

import pytest
import torch
from kamerton_python_test_support.q8_hard_cases import (
    Q8DecodeCase,
    Q8EncodeCase,
    assert_canonical_decoding,
    assert_canonical_encoding,
    parametrize_hard_q8_decodes,
    parametrize_hard_q8_encodes,
)

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton._internal.optimizer_device_adapter import OptimizerCodebookStorage
from kamerton_triton._internal.optimizer_reset_adapter import _load_program_modules
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor

pytestmark = pytest.mark.rocm

_BLOCK = 256
_SIGNED_ZERO_CODE = 127


class WhenTheShippedQ8KernelsMeetTheSharedHardCases:
    @parametrize_hard_q8_encodes
    def should_store_the_canonical_codes_and_scale_when_a_hard_block_is_encoded(
        self, case: Q8EncodeCase
    ) -> None:
        # Given: the hard block as its moment and a zero block as the other, on the GPU
        anchor = require_gpu_anchor()
        device = torch_backend.logical_tensor(anchor).device
        block = torch.from_numpy(case.values().copy()).to(device)
        other = torch.zeros_like(block)
        first, second = (block, other) if case.signed else (other, block)
        codes = tuple(torch.empty((_BLOCK,), dtype=torch.uint8, device=device) for _ in range(2))
        scales = tuple(torch.empty((1,), dtype=torch.float32, device=device) for _ in range(2))
        status = torch_backend.allocate_control_flag(anchor)
        tables = OptimizerCodebookStorage().acquire(anchor)
        module, _reset = _load_program_modules()
        # When: the production encode kernel runs once over the block
        module._clear_status_kernel[(1,)](status, enable_fp_fusion=STRICT_ENABLE_FP_FUSION)
        module._encode_blockwise_moments_kernel[(1,)](
            first,
            second,
            codes[0],
            scales[0],
            codes[1],
            scales[1],
            status,
            _BLOCK,
            tables.signed_tensor,
            tables.unsigned_tensor,
            block_size=_BLOCK,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        torch_backend.synchronize_current_stream(anchor)
        # Then: the status is clean, and codes and scale equal the canonical codec's
        moment = 0 if case.signed else 1
        assert torch_backend.read_control_flag(status) == 0
        assert_canonical_encoding(case, codes[moment].cpu().numpy(), scales[moment].cpu().numpy())

    @parametrize_hard_q8_decodes
    def should_return_the_canonical_words_when_every_code_is_decoded_with_a_hard_scale(
        self, case: Q8DecodeCase
    ) -> None:
        # Given: every code with the hard scale as one moment, a canonical zero block as the other
        anchor = require_gpu_anchor()
        device = torch_backend.logical_tensor(anchor).device
        codes = torch.from_numpy(case.codes()).to(device)
        scale = torch.from_numpy(case.scale().copy()).to(device)
        zero_scale = torch.zeros((1,), dtype=torch.float32, device=device)
        signed_zero = torch.full((_BLOCK,), _SIGNED_ZERO_CODE, dtype=torch.uint8, device=device)
        unsigned_zero = torch.zeros((_BLOCK,), dtype=torch.uint8, device=device)
        first_code, first_scale = (codes, scale) if case.signed else (signed_zero, zero_scale)
        second_code, second_scale = (unsigned_zero, zero_scale) if case.signed else (codes, scale)
        decoded = tuple(
            torch.empty((_BLOCK,), dtype=torch.float32, device=device) for _ in range(2)
        )
        status = torch_backend.allocate_control_flag(anchor)
        tables = OptimizerCodebookStorage().acquire(anchor)
        module, _reset = _load_program_modules()
        # When: the production decode kernel runs once over the block
        module._clear_status_kernel[(1,)](status, enable_fp_fusion=STRICT_ENABLE_FP_FUSION)
        module._decode_blockwise_moments_kernel[(1,)](
            first_code,
            first_scale,
            second_code,
            second_scale,
            decoded[0],
            decoded[1],
            status,
            _BLOCK,
            tables.signed_tensor,
            tables.unsigned_tensor,
            block_size=_BLOCK,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        torch_backend.synchronize_current_stream(anchor)
        # Then: the status is clean, and every value has the canonical float32 word
        assert torch_backend.read_control_flag(status) == 0
        assert_canonical_decoding(case, decoded[0 if case.signed else 1].cpu().numpy())
