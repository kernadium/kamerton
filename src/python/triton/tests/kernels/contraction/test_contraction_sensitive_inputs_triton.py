"""Given/When/Then device KAT: measured inputs whose strict words contraction would change.

tests/kernels/contraction/test_contraction_kat_triton.py proves the dot-product reductions with
derived arguments. RMSNorm, SiLU, SwiGLU and softmax cross-entropy mix products and sums with the
backend's exp and square-root lowerings, where no short derivation fixes the words, so each row's
input was measured on the device. It separates the engine's strict route (enable_fp_fusion=False)
from the pinned backend's contraction route, which this test compiles by rebinding every kernel
module's STRICT_ENABLE_FP_FUSION to True for the second evaluation only. The SiLU and SwiGLU
backward rows exercise products and sums whose fused binaries contract on gfx1151. The softmax
probability-tail and loss rows use arguments whose Cody-Waite range-reduction and Horner
polynomial steps in the softmax kernel contract under fp fusion; the loss row is a batch of one,
so no batch mean averages that away.

Every input and published word is a measured_for_named_target literal: it lives in
the hardware-debt registry entry ``python_triton.contraction_sensitive_inputs.gfx1151`` with its
named target, measurement, owner and expiry, never in this file
(tests/runtime/test_hardware_debt_registry_contract.py reconciles the two). On a host whose observed
target is not the registered one the test skips as environment_unavailable naming both targets;
it never fails a machine the words were not measured on. In the registered target measurement on
triton 3.9.0+git0a6e13e6.rocm10.2.0, SiLU forward, SwiGLU forward, softmax cross-entropy backward,
and loss finalization compile to instruction-identical binaries with and without fusion on the named
target, so they have no row. That target observation is not a qualification of another backend.
"""

from __future__ import annotations

import struct
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Final

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView, TensorViewClass
from kamerton_triton.kernels import (
    KernelExecutionScope,
    rms_norm_backward,
    rms_norm_forward,
    silu_backward,
    silu_forward,
    softmax_cross_entropy_forward,
    swiglu_backward,
    swiglu_forward,
)
from tests.kernels.kernel_view_test_support import rank_one_view, rank_two_view
from tests.runtime.device_observation_test_support import require_named_target
from tests.runtime.hardware_debt_test_support import (
    HardwareDebtEntry,
    MeasuredInput,
    MeasuredRow,
    load_hardware_debt_entry,
)

pytestmark = pytest.mark.rocm

type _Outputs = Mapping[str, TensorView]
type _Operation = Callable[[MeasuredRow, HardwareDebtEntry, AbstractContextManager[None]], _Outputs]

ENTRY: Final = "python_triton.contraction_sensitive_inputs.gfx1151"
_CONTIGUOUS: Final = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
_GENERATION: Final = "5" * 64


def _view(measured: MeasuredInput) -> TensorView:
    device = torch.device("cuda")
    if measured.uint32_values is not None:
        values = [float(value) for value in measured.uint32_values]
        return rank_one_view(values, _CONTIGUOUS, dtype=torch.uint32, device=device)
    words = measured.binary32_words or ()
    values = [struct.unpack("<f", struct.pack("<I", word))[0] for word in words]
    if len(measured.shape) == 1:
        return rank_one_view(values, _CONTIGUOUS, dtype=torch.float32, device=device)
    rows, columns = measured.shape
    return rank_two_view(values, (rows, columns), _CONTIGUOUS, dtype=torch.float32, device=device)


def _word(view: TensorView, index: int) -> int:
    tensor = torch_backend.logical_tensor(view).detach().cpu().contiguous()
    return int(tensor.view(torch.uint32).flatten()[index].item())


def _scope(name: str) -> KernelExecutionScope:
    return KernelExecutionScope(name, _GENERATION)


@contextmanager
def _contraction(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Compile every kernel launched inside the block with the backend's contraction route."""

    with monkeypatch.context() as patch:
        for name, module in sorted(sys.modules.items()):
            if name.startswith("kamerton_triton.kernels") and hasattr(
                module, "STRICT_ENABLE_FP_FUSION"
            ):
                patch.setattr(module, "STRICT_ENABLE_FP_FUSION", True)
        yield


def _rms_norm_forward(
    row: MeasuredRow, entry: HardwareDebtEntry, contraction: AbstractContextManager[None]
) -> _Outputs:
    residual, scale = _view(row.inputs["residual_stream"]), _view(row.inputs["normalization_scale"])
    with contraction:
        result = rms_norm_forward(residual, scale, entry.parameters["rms_epsilon"], _scope("rf"))
    return {"normalized": result.normalized}


def _rms_norm_backward(
    row: MeasuredRow, entry: HardwareDebtEntry, contraction: AbstractContextManager[None]
) -> _Outputs:
    residual, scale = _view(row.inputs["residual_stream"]), _view(row.inputs["normalization_scale"])
    scope = _scope("rb")
    forward = rms_norm_forward(residual, scale, entry.parameters["rms_epsilon"], scope)
    with contraction:
        result = rms_norm_backward(forward.cache, _view(row.inputs["result_gradient"]), scope)
    return {
        "input_gradient": result.input_gradient,
        "normalization_scale_gradient": result.normalization_scale_gradient,
    }


def _silu_backward(
    row: MeasuredRow, _entry: HardwareDebtEntry, contraction: AbstractContextManager[None]
) -> _Outputs:
    scope = _scope("sb")
    forward = silu_forward(_view(row.inputs["gate_projection"]), scope)
    with contraction:
        result = silu_backward(forward.cache, _view(row.inputs["result_gradient"]), scope)
    return {"input_gradient": result.input_gradient}


def _swiglu_backward(
    row: MeasuredRow, _entry: HardwareDebtEntry, contraction: AbstractContextManager[None]
) -> _Outputs:
    scope = _scope("wb")
    up, gate = _view(row.inputs["up_projection"]), _view(row.inputs["gate_projection"])
    forward = swiglu_forward(up, gate, scope)
    with contraction:
        result = swiglu_backward(forward.cache, _view(row.inputs["result_gradient"]), scope)
    return {"gate_gradient": result.gate_gradient}


def _softmax_cross_entropy_forward(
    row: MeasuredRow, _entry: HardwareDebtEntry, contraction: AbstractContextManager[None]
) -> _Outputs:
    logits, class_index = _view(row.inputs["logits"]), _view(row.inputs["class_index"])
    with contraction:
        result = softmax_cross_entropy_forward(logits, class_index, _scope("xf"))
    return {"loss": result.loss, "softmax_probability": result.softmax_probability}


# Each registered row id names the operation that published its words.
_OPERATIONS: Final[Mapping[str, _Operation]] = {
    "rms-norm-normalized": _rms_norm_forward,
    "rms-norm-input-grad": _rms_norm_backward,
    "rms-norm-scale-grad": _rms_norm_backward,
    "silu-input-gradient": _silu_backward,
    "swiglu-gate-gradient": _swiglu_backward,
    "softmax-probability-tail": _softmax_cross_entropy_forward,
    "softmax-loss": _softmax_cross_entropy_forward,
}


class WhenStrictKernelsMeetRegisteredContractionSensitiveInputs:
    @pytest.mark.parametrize(
        "row_id",
        (
            pytest.param("rms-norm-normalized", id="rms-norm-normalized"),
            pytest.param("rms-norm-input-grad", id="rms-norm-input-grad"),
            pytest.param("rms-norm-scale-grad", id="rms-norm-scale-grad"),
            pytest.param("silu-input-gradient", id="silu-input-gradient"),
            pytest.param("swiglu-gate-gradient", id="swiglu-gate-gradient"),
            pytest.param("softmax-probability-tail", id="softmax-probability-tail"),
            pytest.param("softmax-loss", id="softmax-loss"),
        ),
    )
    def should_publish_the_registered_strict_word_that_contraction_would_change(
        self, row_id: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the registered measurement, on a host that observes its named target
        entry = load_hardware_debt_entry(ENTRY)
        require_named_target(entry.named_target_id)
        row, operation = entry.rows[row_id], _OPERATIONS[row_id]

        # When: the strict route and a test-only contraction compilation evaluate the input
        strict = operation(row, entry, nullcontext())[row.output]
        strict_word = _word(strict, row.output_index)
        contracted = operation(row, entry, _contraction(monkeypatch))[row.output]
        contracted_word = _word(contracted, row.output_index)

        # Retain actual observations with pytest -s, including when a replacement backend differs.
        print(
            f"contraction_observation row={row_id} "
            f"strict=0x{strict_word:08x} contracted=0x{contracted_word:08x}",
            flush=True,
        )

        # Then: the strict route publishes its registered word and contraction would change it
        assert (strict_word, contracted_word) == (row.strict_word, row.contracted_word)
