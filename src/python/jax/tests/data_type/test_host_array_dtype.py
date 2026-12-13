"""Given/When/Then checks for exact JAX host-array dtype admission."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

_DISABLED_X64_CHECK = (
    "import sys, numpy as np\n"
    "from kamerton_jax._internal import jax_backend\n"
    "from kamerton_jax.data_type import TensorViewError, TensorViewErrorCode\n"
    "assert not jax_backend.exact_x64_host_dtypes_enabled()\n"
    "values = np.asarray([1], dtype=np.dtype(sys.argv[1]))\n"
    "try:\n"
    "    jax_backend.admit_host_array(values)\n"
    "except TensorViewError as error:\n"
    "    assert error.code is TensorViewErrorCode.UNSUPPORTED_ELEMENT_DTYPE\n"
    "    print(error.code.name)\n"
    "else:\n"
    "    raise AssertionError('expected TensorViewError when x64 is disabled')\n"
)


def _disabled_x64_environment() -> dict[str, str]:
    return {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "GPU_DEVICE_ORDINAL": "",
        "HIP_VISIBLE_DEVICES": "",
        "JAX_ENABLE_X64": "0",
        "JAX_PLATFORMS": "cpu",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
        "ROCR_VISIBLE_DEVICES": "",
    }


class WhenExactHostDTypeIsUnavailable:
    @pytest.mark.parametrize(
        "dtype_name",
        (
            pytest.param("float64", id="fp64"),
            pytest.param("uint64", id="uint64"),
        ),
    )
    def should_refuse_precision_loss_when_explicit_x64_dtype_is_admitted(
        self,
        dtype_name: str,
    ) -> None:
        # Given: a fresh child interpreter with JAX_ENABLE_X64=0 and an explicit 64-bit dtype
        environment = _disabled_x64_environment()

        # When: host admission would otherwise narrow the value during device placement
        result = subprocess.run(
            [sys.executable, "-B", "-c", _DISABLED_X64_CHECK, dtype_name],
            env=environment,
            capture_output=True,
            text=True,
            # The child imports the pinned JAX SDK while the suite's other workers compile.
            timeout=300,
            check=False,
        )

        # Then: the typed admission refusal precedes every silently narrowed TensorView
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.strip() == "UNSUPPORTED_ELEMENT_DTYPE"
