"""Given/When/Then: the dense product kernel's emitted AMDGCN for the gfx1151 compile target.

Triton compiles the kernel ahead of time for a named target without a GPU, so this check runs
wherever the Triton package is installed and skips honestly where it is absent. bf16 operands must
reach the gfx11 matrix instruction in every operand orientation the dense facades launch, and with
every candidate tile. The fp32 diagnostic path is the negative control: no matrix instruction and
no fused multiply-add, which keeps its declared forbidden-contraction route true. The device tests
(test_dense_triton.py) check the kernels the runtime actually compiles for the present GPU.
"""

from __future__ import annotations

import importlib
import re
from types import ModuleType
from typing import Final

import pytest

from tests.kernels.kernel_view_test_support import require_triton

pytestmark = pytest.mark.rocm

# compile_target: the gfx11.5 GPU of the benchmark machine, named explicitly so the lowering is
# checked the same way on every host; v_wmma_f32_16x16x16_bf16 is its bf16 matrix instruction.
_COMPILE_TARGET: Final = ("hip", "gfx1151", 32)
_BF16_MATRIX_INSTRUCTION: Final = "v_wmma_f32_16x16x16_bf16"
_FUSED_MULTIPLY_ADD: Final = re.compile(r"^\s+v_(?:pk_)?fmac?_f32\b", re.MULTILINE)
# Which strides are 1 for contiguous operands in each launch (Triton specializes a stride of 1).
_UNIT_STRIDES: Final = {
    "forward": ("left_shared_stride", "right_shared_stride"),
    "input_gradient": ("left_shared_stride", "right_column_stride"),
    "weight_gradient": ("left_row_stride", "right_column_stride"),
}
_CONSTANTS: Final = (
    "has_bias",
    "result_is_bfloat16",
    "block_rows",
    "block_columns",
    "block_shared",
)


def _dense_module() -> ModuleType:
    require_triton()
    return importlib.import_module("kamerton_triton.kernels.dense._dense_triton")


def _amdgcn(operand: str, orientation: str, tile: dict[str, int]) -> str:
    """Compile one launch shape of the product kernel and return its AMDGCN text."""

    module = _dense_module()
    compiler = importlib.import_module("triton.compiler")
    backend = importlib.import_module("triton.backends.compiler")
    kernel = module._strided_matrix_product_kernel
    result = "fp32" if orientation == "weight_gradient" else operand
    pointers = {
        "left_pointer": f"*{operand}",
        "right_pointer": f"*{operand}",
        "bias_pointer": f"*{operand}",
        "result_pointer": f"*{result}",
        "nonfinite_flag_pointer": "*i32",
    }
    constants = {
        "has_bias": orientation == "forward",
        "result_is_bfloat16": result == "bf16",
        **{name: tile[name] for name in ("block_rows", "block_columns", "block_shared")},
        **dict.fromkeys(_UNIT_STRIDES[orientation], 1),
    }
    signature = {
        name: pointers.get(name, "constexpr" if name in constants else "i32")
        for name in kernel.arg_names
    }
    options = {
        "enable_fp_fusion": False,
        "num_warps": tile["num_warps"],
        "num_stages": tile["num_stages"],
    }
    if "waves_per_eu" in tile:
        options["waves_per_eu"] = tile["waves_per_eu"]
    compiled = importlib.import_module("triton").compile(
        compiler.ASTSource(fn=kernel, signature=signature, constexprs=constants),
        target=backend.GPUTarget(*_COMPILE_TARGET),
        options=options,
    )
    text: str = compiled.asm["amdgcn"]
    return text


class WhenBf16OperandsCompileForTheNamedTarget:
    @pytest.mark.parametrize(
        "orientation",
        (
            pytest.param("forward", id="forward-y-equals-x-w-transposed"),
            pytest.param("input_gradient", id="input-gradient-dy-w"),
            pytest.param("weight_gradient", id="weight-gradient-dy-transposed-x"),
        ),
    )
    def should_emit_the_matrix_instruction_in_every_launch_orientation(
        self, orientation: str
    ) -> None:
        # Given: the default tile and one launch orientation of the dense facades
        tile = _dense_module().DEFAULT_TILE

        # When: the kernel compiles for the named target with bf16 operands
        amdgcn = _amdgcn("bf16", orientation, tile)

        # Then: the product runs on the matrix instruction
        assert _BF16_MATRIX_INSTRUCTION in amdgcn

    @pytest.mark.parametrize(
        "orientation",
        (
            pytest.param("forward", id="forward-y-equals-x-w-transposed"),
            pytest.param("input_gradient", id="input-gradient-dy-w"),
            pytest.param("weight_gradient", id="weight-gradient-dy-transposed-x"),
        ),
    )
    def should_emit_the_matrix_instruction_with_every_candidate_tile(
        self, orientation: str
    ) -> None:
        # Given: every tile the autotuner may choose for this launch orientation
        candidates = _dense_module().TILE_CANDIDATES

        # When: the launch compiles with each candidate tile
        emitted = [
            _BF16_MATRIX_INSTRUCTION in _amdgcn("bf16", orientation, tile) for tile in candidates
        ]

        # Then: no tuned choice leaves the matrix instruction
        assert emitted == [True] * len(candidates)


class WhenFp32OperandsCompileForTheNamedTarget:
    @pytest.mark.parametrize(
        "orientation",
        (
            pytest.param("forward", id="forward-y-equals-x-w-transposed"),
            pytest.param("input_gradient", id="input-gradient-dy-w"),
            pytest.param("weight_gradient", id="weight-gradient-dy-transposed-x"),
        ),
    )
    def should_emit_neither_a_matrix_instruction_nor_a_fused_multiply_add(
        self, orientation: str
    ) -> None:
        # Given: the fp32 diagnostic path in one launch orientation
        tile = _dense_module().DEFAULT_TILE

        # When: the kernel compiles for the named target with fp32 operands
        amdgcn = _amdgcn("fp32", orientation, tile)

        # Then: every product is rounded before its add, with no matrix unit involved
        assert "v_wmma" not in amdgcn
        assert _FUSED_MULTIPLY_ADD.findall(amdgcn) == []
