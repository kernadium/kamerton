"""Optional-probe/source-custody controls on explicit CPU doubles, never device evidence."""

import json
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from jax.errors import JaxRuntimeError
from python_producer_versions_test_support import synthetic_producer_versions

from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.capability_runtime import JaxCapabilityObservationOperations
from kamerton_jax._internal.execution_device import JAX_GPU_ROUTE
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine.capability.capability_assessment import (
    CapabilityStorageWitnessMismatchError,
    ExecutedDTypeObservation,
    NativeCapabilityAssessment,
)
from kamerton_jax.runner._producer_identity import ProducerFacts
from kamerton_jax.runner.capabilities import public_capabilities, public_capability_capture
from runner.capabilities.test_capability_evidence import _assessment, _topology


def _facts() -> ProducerFacts:
    return ProducerFacts(
        {"source": {"commit": "a" * 40}, "toolchain": [{"name": "test-double", "version": "1"}]},
        synthetic_producer_versions(),
    )


def _matrix_assessment() -> NativeCapabilityAssessment:
    """Synthetic executed-program records used only for public capture join controls."""
    return replace(
        _assessment(),
        dtypes=tuple(
            replace(
                observation,
                result_dtype=ElementDataType.FP32,
                compiler_text="HloModule structural_only_probe\n",
            )
            for observation in _assessment().dtypes
        ),
    )


def _install(monkeypatch: pytest.MonkeyPatch, *, fail_dtype: bool = False) -> None:
    device = _assessment().device
    monkeypatch.setattr(public_capability_capture, "producer_facts", _facts)
    monkeypatch.setattr(
        public_capability_capture, "observe_capability_target", lambda _anchor, _operations: device
    )
    monkeypatch.setattr(public_capability_capture, "observe_runtime_device", lambda _anchor: device)
    monkeypatch.setattr(
        public_capability_capture, "observe_topology_properties", lambda _anchor: _topology()
    )
    monkeypatch.setattr(
        public_capability_capture, "resident_forward_sequence_rows", lambda _anchor, _route: []
    )

    def dtype_probe(_self: object, _anchor: object, dtype: ElementDataType) -> object:
        if fail_dtype and dtype is ElementDataType.BF16:
            raise NotImplementedError("synthetic BF16 execution unavailable")
        return next(row for row in _assessment().dtypes if row.dtype is dtype)

    def matrix_probe(_self: object, _anchor: object, dtype: ElementDataType) -> object:
        if fail_dtype and dtype is ElementDataType.BF16:
            raise NotImplementedError("synthetic BF16 HLO unavailable")
        return next(row for row in _matrix_assessment().dtypes if row.dtype is dtype)

    operations = JaxCapabilityObservationOperations
    monkeypatch.setattr(operations, "execute_dtype_probe", dtype_probe)
    monkeypatch.setattr(operations, "execute_matrix_probe", matrix_probe)


class WhenOptionalOwnProofCannotBeCaptured:
    @pytest.mark.parametrize(
        "operation",
        (
            pytest.param("execute_dtype_probe", id="native-dtype-runtime-error"),
            pytest.param("execute_matrix_probe", id="native-matrix-compiler-error"),
        ),
    )
    def should_retain_missing_proof_when_the_actual_named_jax_runtime_error_is_raised(
        self, monkeypatch: pytest.MonkeyPatch, operation: str
    ) -> None:
        # Given: the installed SDK's real named runtime/compiler error at an optional proof seam.
        _install(monkeypatch)

        def unavailable(*_arguments: object) -> object:
            raise JaxRuntimeError("UNIMPLEMENTED: synthetic unavailable optional proof")

        monkeypatch.setattr(JaxCapabilityObservationOperations, operation, unavailable)
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: real public acquisition handles that exact vendor exception type.
        captured = public_capabilities.capture_public_capabilities(
            anchor, JAX_GPU_ROUTE, "capabilities.json", ("structural-only",)
        )
        document = json.loads(captured.evidence)
        kind = "type_present" if operation == "execute_dtype_probe" else "library_accelerated"
        identity = "python_jax.gpu_jax.project_owned_jax.bf16." + kind
        # Then: no missing runtime observation becomes a false capability or an engine crash.
        assert b"payload_base64" not in captured.evidence
        assert document["prepared_build_roster"]["path"] in captured.payloads
        assert document["predicate_values"][identity] == "not_claimed"
        assert "JaxRuntimeError" in document["missing_proof"][identity]

    @pytest.mark.parametrize(
        "fault,message",
        (
            pytest.param("foreign", "exact executed observation", id="foreign-observation"),
            pytest.param("reproduced", "reproducing storage witness", id="reproducing-not-false"),
        ),
    )
    def should_reject_false_witness_construction_when_the_observation_is_not_a_failure(
        self, fault: str, message: str
    ) -> None:
        # Given: a foreign record or a genuinely reproducing retained storage observation.
        original = _assessment().dtypes[0]
        observation = cast(ExecutedDTypeObservation, object()) if fault == "foreign" else original
        # When: the actual mismatch record constructor validates this proposed false witness.
        with pytest.raises(ValueError, match=message) as failure:
            CapabilityStorageWitnessMismatchError(observation, original.output_words)
        # Then: a missing exact record or successful readback cannot be labeled false.
        assert message in str(failure.value)

    @pytest.mark.parametrize(
        "field",
        (
            pytest.param("dtype", id="crossed-requested-dtype"),
            pytest.param("result_dtype", id="crossed-result-dtype"),
        ),
    )
    def should_reject_crossed_failed_storage_when_its_requested_dtype_does_not_join(
        self, monkeypatch: pytest.MonkeyPatch, field: str
    ) -> None:
        # Given: a retained failure belongs to a different requested or result storage dtype.
        _install(monkeypatch)
        original = _assessment().dtypes[0]
        crossed = (
            replace(original, dtype=ElementDataType.FP32)
            if field == "dtype"
            else replace(original, result_dtype=ElementDataType.FP32)
        )

        def probe(*_arguments: object) -> object:
            raise CapabilityStorageWitnessMismatchError(crossed, (0, 0, 0))

        monkeypatch.setattr(JaxCapabilityObservationOperations, "execute_dtype_probe", probe)
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: public acquisition checks that completed failure against the requested BF16 slot.
        with pytest.raises(ValueError, match="crossed its requested dtype") as failure:
            public_capability_capture.capture_public_observations(anchor, JAX_GPU_ROUTE)
        # Then: an otherwise exact record cannot supply a negative for another dtype.
        assert str(failure.value) == "failed storage witness crossed its requested dtype"

    @pytest.mark.parametrize(
        "operation,error",
        (
            pytest.param(
                "execute_dtype_probe", TypeError("programming error"), id="dtype-typeerror"
            ),
            pytest.param(
                "execute_matrix_probe", AssertionError("programming error"), id="matrix-assertion"
            ),
            pytest.param(
                "execute_dtype_probe", RuntimeError("unexpected crash"), id="dtype-runtime"
            ),
        ),
    )
    def should_propagate_programming_crashes_when_optional_proof_acquisition_runs(
        self, monkeypatch: pytest.MonkeyPatch, operation: str, error: Exception
    ) -> None:
        # Given: a synthetic observation port with a programming crash, not an unavailable feature.
        _install(monkeypatch)

        def crash(*_arguments: object) -> object:
            raise error

        monkeypatch.setattr(JaxCapabilityObservationOperations, operation, crash)
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: the real public acquisition attempts its optional probes.
        with pytest.raises(type(error), match=str(error)) as failure:
            public_capability_capture.capture_public_observations(anchor, JAX_GPU_ROUTE)
        # Then: the crash is not converted into a successful not_claimed capture.
        assert failure.value is error

    def should_bind_false_to_readback_when_a_completed_storage_witness_does_not_reproduce(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: synthetic executed BF16 with retained compiler custody but wrong words.
        _install(monkeypatch)
        original = _assessment().dtypes[0]
        failed = replace(original, output_words=(0, 0, 0))

        def probe(_self: object, _anchor: object, dtype: ElementDataType) -> object:
            if dtype is ElementDataType.BF16:
                raise CapabilityStorageWitnessMismatchError(failed, original.output_words)
            return next(row for row in _assessment().dtypes if row.dtype is dtype)

        monkeypatch.setattr(JaxCapabilityObservationOperations, "execute_dtype_probe", probe)
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: public capture serializes the completed failing witness and resolves its predicate.
        captured = public_capabilities.capture_public_capabilities(
            anchor, JAX_GPU_ROUTE, "capability.json", ("structural-only",)
        )
        document = json.loads(captured.evidence)
        identity = "python_jax.gpu_jax.project_owned_jax.bf16.type_present"
        rows = json.loads(json.dumps(captured.capabilities))["predicate_rows"]
        row = next(row for row in rows if row["predicate_id"] == identity)
        witness = document["observations"]["dtype_observations"][0]
        # Then: false has a resolving reference to the successful capability evidence, not a gap.
        assert row["predicate_value"] is False and row["evidence_reference"] is not None
        assert row["evidence_reference"]["evidence_json_pointer"] == "/predicate_values/" + identity
        assert document["predicate_values"][identity] is False
        assert identity not in document["missing_proof"]
        assert witness["storage_witness_passed"] is False
        assert witness["output_words"] == [0, 0, 0]
        assert witness["expected_output_words"] == list(original.output_words)
        assert witness["compiler_text_sha256"]

    def should_name_each_failed_probe_without_inference_or_disassembly_dependency(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: explicit BF16 proof failures and successful synthetic FP32 observations.
        _install(monkeypatch, fail_dtype=True)
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: actual public acquisition and projection finish without optional ISA tools.
        captured = public_capabilities.capture_public_capabilities(
            anchor, JAX_GPU_ROUTE, "capability.json", ("structural-only",)
        )
        document = json.loads(captured.evidence)
        # Then: BF16 dtype/library and both matrix proofs are named gaps, never False.
        assert b"payload_base64" not in captured.evidence
        assert len(document["missing_proof"]) == 5
        values = document["predicate_values"]
        assert values["python_jax.gpu_jax.project_owned_jax.bf16.type_present"] == "not_claimed"
        assert (
            values["python_jax.gpu_jax.project_owned_jax.bf16.library_accelerated"] == "not_claimed"
        )
        assert values["python_jax.gpu_jax.project_owned_jax.fp32.type_present"] is True
        assert captured.capabilities["dtype_denominator_id"] == "kamerton:engine_protocol:1.0"
        residency = document["prepared_training_state_residency"]
        assert len(residency) == 4
        assert all(len(row["resolved_execution"]) == 11 for row in residency)

    @pytest.mark.parametrize(
        "fault",
        (
            pytest.param("source", id="source-drift"),
            pytest.param("device", id="device-drift"),
            pytest.param("foreign", id="foreign-probe-record"),
        ),
    )
    def should_refuse_integrity_faults_without_reclassifying_them_as_missing_proof(
        self, monkeypatch: pytest.MonkeyPatch, fault: str
    ) -> None:
        # Given: completed synthetic observations with one source/device/type integrity fault.
        _install(monkeypatch)
        if fault == "source":
            facts = iter((_facts(), replace(_facts(), producer={"changed": True})))
            monkeypatch.setattr(public_capability_capture, "producer_facts", lambda: next(facts))
        elif fault == "device":
            monkeypatch.setattr(
                public_capability_capture,
                "observe_runtime_device",
                lambda _anchor: replace(_assessment().device, runtime_device_kind="changed"),
            )
        else:
            monkeypatch.setattr(
                JaxCapabilityObservationOperations,
                "execute_dtype_probe",
                lambda *_arguments: object(),
            )
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        # When: the actual acquisition boundary checks its immutable producer/device/record join.
        with pytest.raises((RuntimeError, ValueError)):
            public_capability_capture.capture_public_observations(anchor, JAX_GPU_ROUTE)
        # Then: no public success or substituted target is returned from an integrity fault.
        assert fault in ("source", "device", "foreign")
