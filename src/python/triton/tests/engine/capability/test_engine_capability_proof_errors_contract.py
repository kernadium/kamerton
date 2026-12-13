"""Optional proof errors stay unknown; programming and allocation failures remain failures."""

from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import capability_runtime, torch_backend
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine.capability.capability_probe import (
    DTypeProbeObservation,
    ExecutedKernelProbe,
    _attempt_probe,
)


class _CompilerError(Exception):
    """Explicit structural SDK double; actual installed classes get separate CPU-masked checks."""


class _ResourcesError(Exception):
    pass


class _StaticAssertionError(_CompilerError):
    pass


_CompilerError.__module__ = "triton.compiler.errors"
_ResourcesError.__module__ = "triton.runtime.errors"
_StaticAssertionError.__module__ = "triton.compiler.errors"


def observe_optional_proof_failure(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> ExecutedKernelProbe:
    """Exercise the actual adapter/engine join without compiling or accessing a device."""

    def unavailable(*_arguments: object) -> object:
        raise error

    monkeypatch.setattr(capability_runtime, "execute_vector_probe", unavailable)
    anchor = torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))
    return _attempt_probe(
        capability_runtime.TorchCapabilityProbeOperations().execute_vector_probe,
        anchor,
        ElementDataType.BF16,
    )


def _install_error_types(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        capability_runtime,
        "_triton_proof_error_types",
        lambda: (_CompilerError, _ResourcesError, _StaticAssertionError),
    )


class WhenAnOptionalProofFails:
    @pytest.mark.parametrize(
        "error",
        (
            pytest.param(torch.AcceleratorError("named accelerator unavailable"), id="accelerator"),
            pytest.param(_CompilerError("compiler proof unavailable"), id="compiler-type-double"),
            pytest.param(_ResourcesError("resource limit exceeded"), id="resources-type-double"),
        ),
    )
    def should_name_missing_proof_when_a_recognized_vendor_failure_prevents_readback(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception
    ) -> None:
        # Given: exact Torch error or explicit structural doubles for lazy Triton SDK imports.
        _install_error_types(monkeypatch)
        # When: the real optional adapter and engine boundary retain that recognized failure.
        probe = observe_optional_proof_failure(error, monkeypatch)
        observed = DTypeProbeObservation(ElementDataType.BF16, probe, probe)
        # Then: absence of a completed readback is unknown, with the actual named cause retained.
        assert observed.type_present == "not_claimed"
        assert probe.executed is False and probe.failure_code == type(error).__name__
        assert str(error) in str(probe.evidence_document()["failure_detail"])
        assert type(error).__name__ in str(observed.missing_proof("type_present"))

    @pytest.mark.parametrize(
        "factory",
        (
            pytest.param(lambda: TypeError("bug"), id="programming-typeerror"),
            pytest.param(lambda: AssertionError("bug"), id="programming-assertion"),
            pytest.param(lambda: RuntimeError("bug"), id="unclassified-runtime-crash"),
            pytest.param(lambda: MemoryError("allocation failed"), id="host-allocation"),
            pytest.param(
                lambda: torch.OutOfMemoryError("allocation failed"), id="device-allocation"
            ),
            pytest.param(
                lambda: _StaticAssertionError("static_assert failed"), id="compiler-assertion"
            ),
        ),
    )
    def should_propagate_failures_when_the_error_does_not_mean_optional_proof_unavailable(
        self, monkeypatch: pytest.MonkeyPatch, factory: Callable[[], Exception]
    ) -> None:
        # Given: a programming, assertion or allocation error, not an unavailable-proof observation.
        _install_error_types(monkeypatch)
        error = factory()
        # When: actual optional proof acquisition reaches that error.
        with pytest.raises(type(error)) as failure:
            observe_optional_proof_failure(error, monkeypatch)
        # Then: neither source bugs nor allocation failure become successful capability reports.
        assert failure.value is error

    @pytest.mark.parametrize(
        "cause",
        (
            pytest.param(TypeError("source bug"), id="compiler-wraps-typeerror"),
            pytest.param(AssertionError("source bug"), id="compiler-wraps-assertion"),
        ),
    )
    def should_preserve_compiler_failure_when_its_cause_is_a_programming_error(
        self, monkeypatch: pytest.MonkeyPatch, cause: Exception
    ) -> None:
        # Given: a named compiler exception explicitly wraps a Python programming failure.
        _install_error_types(monkeypatch)
        error = _CompilerError("compiler source failure")
        error.__cause__ = cause
        # When: the real adapter checks both the named exception and its underlying cause.
        with pytest.raises(_CompilerError) as failure:
            observe_optional_proof_failure(error, monkeypatch)
        # Then: the exception retains its source-bug cause, not a missing hardware-proof claim.
        assert failure.value is error and failure.value.__cause__ is cause
