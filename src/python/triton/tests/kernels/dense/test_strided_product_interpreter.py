"""Given/When/Then: the dense product kernel on Triton's CPU interpreter, through the facades.

The cases run once, in a child process, because TRITON_INTERPRET is read when the kernels are
defined (tests/kernels/dense/strided_product_interpreter_test_support.py). They need the Triton
package but no GPU, and skip honestly where Triton is absent (the CPU quality environment).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final, cast

import pytest

from kamerton_triton.data_type import TensorViewClass
from tests.kernels.kernel_view_test_support import require_triton

pytestmark = pytest.mark.rocm

_PACKAGE_ROOT: Final = Path(__file__).resolve().parents[3]
_SUPPORT: Final = "tests.kernels.dense.strided_product_interpreter_test_support"


@pytest.fixture(scope="module")
def observations(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Run every interpreter case once in a fresh interpreter and decode its observations."""

    require_triton()
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(sys.path),
        "TRITON_CACHE_DIR": str(tmp_path_factory.mktemp("triton-cache")),
        "TRITON_INTERPRET": "1",
    }
    completed = subprocess.run(
        [sys.executable, "-m", _SUPPORT],
        cwd=_PACKAGE_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return cast(dict[str, object], json.loads(completed.stdout.splitlines()[-1]))


class WhenTheProductKernelRunsOnTheInterpreter:
    @pytest.mark.parametrize(
        "operation",
        (
            pytest.param("forward", id="forward-with-bias"),
            pytest.param("input_gradient", id="input-gradient"),
            pytest.param("weight_gradient", id="weight-gradient-fp32-store"),
            pytest.param("matrix", id="standalone-matrix-multiplication"),
        ),
    )
    @pytest.mark.parametrize(
        "dtype",
        (
            pytest.param("bf16", id="bf16"),
            pytest.param("fp32", id="fp32"),
        ),
    )
    @pytest.mark.parametrize(
        "view_class",
        (
            pytest.param(TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR, id="row-major"),
            pytest.param(TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET, id="transposed"),
            pytest.param(TensorViewClass.OFFSET_CONTIGUOUS, id="storage-offset"),
            pytest.param(TensorViewClass.STRIDED_NONCONTIGUOUS, id="strided"),
        ),
    )
    def should_store_the_exactly_rounded_result_of_every_partial_tile(
        self,
        observations: dict[str, object],
        operation: str,
        dtype: str,
        view_class: TensorViewClass,
    ) -> None:
        # Given: integer operands whose fp32 partial sums are exact, on edge tiles of every side
        case = cast(dict[str, list[int]], observations[f"{operation}-{dtype}-{view_class.value}"])

        # When: the facade's launch ran on the interpreter
        observed = case["observed"]

        # Then: the stored bits are the float64 result rounded once to the destination dtype
        assert observed == case["expected"]


class WhenANonfiniteValueReachesTheProduct:
    @pytest.mark.parametrize(
        ("case", "status"),
        (
            pytest.param("bf16-nan-operand", "nonfinite", id="bf16-nan-operand"),
            pytest.param("fp32-infinite-operand", "nonfinite", id="fp32-infinite-times-zero"),
            pytest.param("bf16-midpoint-store", "nonfinite", id="bf16-store-rounds-to-infinity"),
            pytest.param("fp32-store-of-the-midpoint", "completed", id="fp32-store-stays-finite"),
        ),
    )
    def should_raise_the_flag_only_for_a_nonfinite_stored_value(
        self, observations: dict[str, object], case: str, status: str
    ) -> None:
        # Given: one product whose operands or destination meet the nonfinite boundary
        observed = observations[case]

        # When: its facade completed or refused on the interpreter
        refused = observed != "completed"

        # Then: only a NaN, an infinity or a bf16 store at the infinity midpoint refuses
        assert (observed, refused) == (status, status != "completed")
