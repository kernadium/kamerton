"""Given/When/Then contracts for the physical capability probes on CPU structural doubles.

``execute_capability_probes`` observes the runtime device, then attempts one vector (SiLU) and
one GEMM probe per dtype of the capability denominator and keeps each attempt as an
executed or failed observation. The kernel modules are recording fakes that return compiled-kernel
metadata; the executable-device predicate, runtime observation and device synchronization are
the only other replaced seams. Every test fixes one observation rule or one refusal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from kamerton_triton._internal import capability_runtime, torch_backend
from kamerton_triton._internal.capability_runtime import TorchCapabilityProbeOperations
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine.capability.capability_identity import CapabilitySnapshotError
from kamerton_triton.engine.capability.capability_probe import (
    CAPABILITY_DTYPE_DENOMINATOR,
    CapabilityProbeObservations,
    DTypeProbeObservation,
    ExecutedKernelProbe,
    _failed_probe,
    execute_capability_probes,
)
from kamerton_triton.engine.capability.capability_query import _compose_capability_snapshot
from kamerton_triton.kernels.activation import _activation_support as activation_support
from kamerton_triton.kernels.matrix import (
    _matrix_multiplication_support as matrix_support,
)
from tests.kernels.kernel_launch_test_support import FAKE_DEFAULT_TILE, consume_compile_policy
from tests.runner.capabilities.capability_test_support import (
    PRODUCER_IDENTITY,
    capability_observations,
)


def _compiled(fusion: object = False) -> SimpleNamespace:
    return SimpleNamespace(
        metadata=SimpleNamespace(
            hash="c" * 64,
            backend_name="hip",
            triton_version="3.8.0",
            warp_size=32,
            shared=0,
            matrix_instr_nonkdim=0,
            enable_fp_fusion=fusion,
        )
    )


@dataclass
class _ProbeKernels:
    """Clear, SiLU and GEMM fakes; each probe kernel may fail, raise the flag or write a word."""

    failing: frozenset[ElementDataType] = frozenset()
    raised_flag: bool = False
    result_word: float = 0.0
    fusion: object = False
    launched: list[str] = field(default_factory=list)

    def _clear(self, target: torch.Tensor) -> None:
        target.zero_()

    def _probe(self, name: str) -> Callable[..., object]:
        def launch(*arguments: object, **_keywords: object) -> object:
            positions = (1, 2) if name == "silu" else (3, 4)
            result, flag = (cast(torch.Tensor, arguments[index]) for index in positions)
            self.launched.append(name)
            if result.dtype in {_TORCH[dtype] for dtype in self.failing}:
                raise NotImplementedError(f"synthetic {name} launch unavailable")
            result.fill_(self.result_word)
            flag.fill_(1 if self.raised_flag else 0)
            return _compiled(self.fusion)

        return launch

    def module(self, name: str) -> SimpleNamespace:
        kernel = "_silu_forward_kernel" if name == "silu" else "_strided_matrix_product_kernel"
        return SimpleNamespace(
            _clear_flag_kernel=_Launchable(self._clear),
            DEFAULT_TILE=FAKE_DEFAULT_TILE,
            **{kernel: _Launchable(self._probe(name))},
        )


class _Launchable:
    def __init__(self, action: Callable[..., object]) -> None:
        self._action = action

    def __getitem__(self, _grid: tuple[int, ...]) -> Callable[..., object]:
        def launch(*arguments: object, **keywords: object) -> object:
            return self._action(*arguments, **consume_compile_policy(keywords))

        return launch


_TORCH = {
    ElementDataType.BF16: torch.bfloat16,
    ElementDataType.FP16: torch.float16,
    ElementDataType.FP32: torch.float32,
}


def _anchor() -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.zeros((1,), dtype=torch.float32))


def _install(monkeypatch: pytest.MonkeyPatch, kernels: _ProbeKernels) -> list[TensorView]:
    synchronized: list[TensorView] = []
    runtime = capability_observations().runtime_device
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(capability_runtime, "observe_capability_runtime_device", lambda _v: runtime)
    monkeypatch.setattr(capability_runtime, "synchronize_device", synchronized.append)
    monkeypatch.setattr(activation_support, "load_kernel_module", lambda: kernels.module("silu"))
    monkeypatch.setattr(matrix_support, "load_kernel_module", lambda: kernels.module("gemm"))
    return synchronized


class WhenEveryProbeExecutes:
    def should_observe_both_probes_for_every_dtype_of_the_denominator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: probe kernels that compile under the forbidden contraction policy
        kernels = _ProbeKernels()
        synchronized = _install(monkeypatch, kernels)

        # When: the capability probes run on one anchor
        observations = execute_capability_probes(_anchor(), TorchCapabilityProbeOperations())

        # Then: BF16 and FP32 hold executed vector/GEMM probes; FP16 is not required.
        assert tuple(probe.dtype for probe in observations.dtype_probes) == (
            CAPABILITY_DTYPE_DENOMINATOR
        )
        documents = [
            (probe.vector_probe.evidence_document(), probe.gemm_probe.evidence_document())
            for probe in observations.dtype_probes
        ]
        assert all(document == documents[0][0] for pair in documents for document in pair)
        assert documents[0][0]["contraction_policy"] == "forbid"
        assert kernels.launched == ["silu", "gemm"] * 2 and len(synchronized) == 4
        assert [probe.type_present for probe in observations.dtype_probes] == [True] * 2


class WhenAProbeExecutionFails:
    def should_propagate_programming_crashes_when_an_optional_probe_is_attempted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an actual adapter seam raises a programming TypeError, not unavailable proof.
        _install(monkeypatch, _ProbeKernels())

        def crash(*_arguments: object) -> object:
            raise TypeError("synthetic programming crash")

        monkeypatch.setattr(TorchCapabilityProbeOperations, "execute_vector_probe", crash)
        # When: the engine attempts the optional probe through that port.
        with pytest.raises(TypeError, match="synthetic programming crash") as failure:
            execute_capability_probes(_anchor(), TorchCapabilityProbeOperations())
        # Then: no unsuccessful execution becomes a successful not_claimed snapshot.
        assert str(failure.value) == "synthetic programming crash"

    @pytest.mark.parametrize(
        ("kernels", "failure_code"),
        (
            pytest.param(
                _ProbeKernels(failing=frozenset({ElementDataType.FP32})),
                "NotImplementedError",
                id="launch-raises",
            ),
        ),
    )
    def should_retain_a_negative_observation_named_by_the_failure_class(
        self, monkeypatch: pytest.MonkeyPatch, kernels: _ProbeKernels, failure_code: str
    ) -> None:
        # Given: an explicitly unavailable compiled route, without an executed readback.
        _install(monkeypatch, kernels)

        # When: the capability probes run
        observations = execute_capability_probes(_anchor(), TorchCapabilityProbeOperations())

        # Then: FP32's failed probe leaves a named gap, never inferred type absence.
        failed = observations.dtype_probes[1]
        assert failed.vector_probe.evidence_document() == {
            "executed": False,
            "failure_code": failure_code,
        }
        assert (failed.type_present, failed.library_accelerated) == ("not_claimed", "not_claimed")
        assert failed.native_matrix_core_on_this_device == "not_claimed"
        assert failed.missing_proof("type_present")

    @pytest.mark.parametrize(
        "kernels,expected_words,expected_flag",
        (
            pytest.param(_ProbeKernels(raised_flag=True), [0], 1, id="nonfinite-flag"),
            pytest.param(_ProbeKernels(result_word=-0.0), [2147483648], 0, id="negative-zero"),
        ),
    )
    def should_retain_false_with_readback_when_executed_storage_does_not_reproduce(
        self,
        monkeypatch: pytest.MonkeyPatch,
        kernels: _ProbeKernels,
        expected_words: list[int],
        expected_flag: int,
    ) -> None:
        # Given: an actual CPU structural double completes but its storage witness fails.
        _install(monkeypatch, kernels)
        # When: the real adapter reads the output and the engine retains the compiled observation.
        observations = execute_capability_probes(_anchor(), TorchCapabilityProbeOperations())
        failed = observations.dtype_probes[1]
        document = failed.vector_probe.evidence_document()
        snapshot = _compose_capability_snapshot(observations, PRODUCER_IDENTITY)
        # Then: a resolving failed witness proves false, distinct from unavailable proof.
        assert failed.type_present is False and failed.missing_proof("type_present") is None
        assert document["executed"] is True and document["zero_result_verified"] is False
        assert document["output_words"] == expected_words
        assert document["nonfinite_flag"] == expected_flag
        assert document["expected_output_words"] == [0]
        assert document["kernel_identity_sha256"] == "c" * 64
        row = snapshot.dtype_capabilities[1]
        assert row.type_present is False and row.type_present_query is not None
        assert (
            snapshot.evidence_artifact.resolve_json_pointer("/dtype_predicates/1/type_present")
            is False
        )

    def should_refuse_an_executed_probe_that_compiled_with_contraction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: probe kernels whose compiled metadata enables fp fusion
        _install(monkeypatch, _ProbeKernels(fusion=True))

        # When: the capability probes run
        with pytest.raises(CapabilitySnapshotError) as refused:
            execute_capability_probes(_anchor(), TorchCapabilityProbeOperations())

        # Then: no executed observation may claim the forbidden contraction policy
        assert str(refused.value) == (
            "executed kernel probe did not compile under the forbidden contraction policy"
        )

    def should_let_an_allocation_failure_propagate_uncaught(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an allocator that runs out of memory during the first probe
        _install(monkeypatch, _ProbeKernels())

        def exhausted(*_arguments: object) -> torch.Tensor:
            raise MemoryError("synthetic probe allocation failure")

        monkeypatch.setattr(torch_backend, "allocate_tensor", exhausted)

        # When: the capability probes run
        with pytest.raises(MemoryError) as raised:
            execute_capability_probes(_anchor(), TorchCapabilityProbeOperations())

        # Then: memory exhaustion is never recorded as a negative capability observation
        assert str(raised.value) == "synthetic probe allocation failure"


class WhenTheProbeAnchorIsRefused:
    def should_refuse_an_anchor_that_is_not_an_exact_view(self) -> None:
        # Given: a framework tensor instead of an admitted TensorView
        anchor = torch.zeros((1,))

        # When: the probes are asked to run on it
        with pytest.raises(CapabilitySnapshotError) as refused:
            execute_capability_probes(anchor, TorchCapabilityProbeOperations())  # type: ignore[arg-type]  # negative control: exactness is checked at run time

        # Then: the anchor type is refused before any device query
        assert str(refused.value) == "capability query requires an exact TensorView anchor"

    def should_refuse_an_anchor_without_an_executable_device(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a device predicate that observes no executable GPU
        kernels = _ProbeKernels()
        _install(monkeypatch, kernels)
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: False)

        # When: the probes run
        with pytest.raises(CapabilitySnapshotError) as refused:
            execute_capability_probes(_anchor(), TorchCapabilityProbeOperations())

        # Then: the query is refused and no kernel was launched
        assert str(refused.value) == "capability query requires an executable GPU anchor"
        assert kernels.launched == []

    def should_chain_a_runtime_observation_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a runtime whose target observation fails
        _install(monkeypatch, _ProbeKernels())

        def unobserved(_view: object) -> object:
            raise RuntimeError("the selected runtime did not expose its exact target identity")

        monkeypatch.setattr(capability_runtime, "observe_capability_runtime_device", unobserved)

        # When: the probes run
        with pytest.raises(CapabilitySnapshotError) as refused:
            execute_capability_probes(_anchor(), TorchCapabilityProbeOperations())

        # Then: the failure is the typed observation refusal and keeps its cause
        assert str(refused.value) == "capability device observation failed"
        assert isinstance(refused.value.__cause__, RuntimeError)

    def should_refuse_an_anchor_that_changed_during_probing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: probe kernels whose last synchronization rebinds the anchor's storage
        anchor = _anchor()
        _install(monkeypatch, _ProbeKernels())
        synchronizations: list[int] = []

        def rebind(_view: object) -> None:
            synchronizations.append(1)
            if len(synchronizations) == 4:
                torch_backend.logical_tensor(anchor).set_(torch.zeros((1,)).untyped_storage())

        monkeypatch.setattr(capability_runtime, "synchronize_device", rebind)

        # When: the probes run
        with pytest.raises(CapabilitySnapshotError) as refused:
            execute_capability_probes(anchor, TorchCapabilityProbeOperations())

        # Then: the final reauthentication refuses the changed anchor
        assert str(refused.value) == "capability device anchor changed during probing"


def _executed(**changes: object) -> ExecutedKernelProbe:
    fields: dict[str, object] = {
        "executed": True,
        "kernel_identity_sha256": "c" * 64,
        "runtime_backend": "hip",
        "runtime_version": "3.8.0",
        "wave_width": 32,
        "shared_memory_bytes": 0,
        "matrix_instruction_non_k_dimension": 0,
        "failure_code": None,
        "contraction_policy": "forbid",
    }
    fields.update(changes)
    return ExecutedKernelProbe(**fields)  # type: ignore[arg-type]  # negative control: forged field values


class WhenAProbeObservationIsConstructed:
    @pytest.mark.parametrize(
        ("changes", "message"),
        (
            pytest.param(
                {"executed": 1},
                "kernel probe execution state must be boolean",
                id="integer-execution-state",
            ),
            pytest.param(
                {"kernel_identity_sha256": "C" * 64},
                "executed kernel probe metadata is incomplete",
                id="uppercase-kernel-identity",
            ),
            pytest.param(
                {"wave_width": 0},
                "executed kernel probe metadata is incomplete",
                id="zero-wave-width",
            ),
            pytest.param(
                {"failure_code": "RuntimeError"},
                "executed kernel probe metadata is incomplete",
                id="executed-with-failure",
            ),
            pytest.param(
                {"executed": False, "contraction_policy": None, "failure_code": "RuntimeError"},
                "failed kernel probe fields are incomplete or mixed",
                id="failed-with-metadata",
            ),
        ),
    )
    def should_refuse_inconsistent_fields(self, changes: dict[str, object], message: str) -> None:
        # Given: probe fields with one inconsistency

        # When: the observation is constructed
        with pytest.raises(CapabilitySnapshotError) as refused:
            _executed(**changes)

        # Then: the exact field rule is named
        assert str(refused.value) == message

    def should_name_an_anonymous_failure_class_as_unknown(self) -> None:
        # Given: an exception class whose name is empty
        anonymous = type("Anonymous", (Exception,), {})
        anonymous.__name__ = ""

        # When: it becomes a failed probe observation
        probe = _failed_probe(anonymous())

        # Then: the failure code falls back to the closed unknown code
        assert probe.evidence_document() == {
            "executed": False,
            "failure_code": "unknown_probe_failure",
        }

    @pytest.mark.parametrize(
        ("build", "message"),
        (
            pytest.param(
                lambda probe: DTypeProbeObservation(ElementDataType.UINT8, probe, probe),
                "dtype probe is outside the capability denominator",
                id="dtype-outside-denominator",
            ),
            pytest.param(
                lambda probe: DTypeProbeObservation(ElementDataType.FP32, object(), probe),  # type: ignore[arg-type]  # negative control: a non-probe vector observation
                "vector probe must be an exact observation",
                id="vector-probe-not-exact",
            ),
            pytest.param(
                lambda probe: DTypeProbeObservation(ElementDataType.FP32, probe, object()),  # type: ignore[arg-type]  # negative control: a non-probe GEMM observation
                "GEMM probe must be an exact observation",
                id="gemm-probe-not-exact",
            ),
            pytest.param(
                lambda _probe: CapabilityProbeObservations(object(), ()),  # type: ignore[arg-type]  # negative control: a non-runtime device
                "runtime device properties must be exact",
                id="runtime-not-exact",
            ),
            pytest.param(
                lambda probe: CapabilityProbeObservations(
                    capability_observations().runtime_device,
                    (DTypeProbeObservation(ElementDataType.FP32, probe, probe),),
                ),
                "dtype probes must preserve the complete denominator",
                id="partial-denominator",
            ),
        ),
    )
    def should_refuse_an_observation_outside_its_rules(
        self, build: Callable[[ExecutedKernelProbe], object], message: str
    ) -> None:
        # Given: one valid executed probe observation
        probe = _executed()

        # When: an enclosing observation breaks one rule
        with pytest.raises(CapabilitySnapshotError) as refused:
            build(probe)

        # Then: the exact rule is named
        assert str(refused.value) == message
