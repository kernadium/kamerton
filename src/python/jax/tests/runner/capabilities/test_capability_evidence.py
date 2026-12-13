"""Capability sidecar custody and executed-dtype wire controls using explicit doubles."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
import rfc8785
from kamerton_python_shared.capability.compiler_emission import EmittedCapabilityFile
from kamerton_python_shared.capability.payloads import (
    CapabilityPayloadCollector,
    CapturedCapabilityEvidence,
    require_matching_capability_payloads,
    require_payload_reference,
)
from kamerton_python_shared.runner.capability_projection import PublicCapabilityCapture

from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.execution_device import JAX_GPU_ROUTE
from kamerton_jax.engine.capability.capability_assessment import (
    CAPABILITY_DTYPES,
    ExecutedDTypeObservation,
    NativeCapabilityAssessment,
)
from kamerton_jax.engine.capability.capability_observation import (
    JAX_COMPUTE_CAPABILITY_SCHEME,
    CapabilityRuntimeDevice,
    CapabilityTargetNotObservedError,
)
from kamerton_jax.engine.capability.capability_topology import (
    TOPOLOGY_RUNTIME_PROPERTIES,
    TopologyPropertyObservation,
    topology_query_documents,
)
from kamerton_jax.runner.__main__ import execute_ordinary_operation
from kamerton_jax.runner.capabilities import (
    _capability_admission,
    capability_evidence,
    public_capabilities,
)
from kamerton_jax.runner.capabilities.capability_evidence import executed_dtype_document
from runner.capabilities.test_current_capability_observation import _capability_request


def _assessment() -> NativeCapabilityAssessment:
    return NativeCapabilityAssessment(
        CapabilityRuntimeDevice(
            "gfx1151:structural-double",
            0,
            0,
            "structural-double",
            JAX_COMPUTE_CAPABILITY_SCHEME,
        ),
        tuple(
            ExecutedDTypeObservation(
                dtype,
                (0,),
                f"structural compiler text {dtype.value}",
                dtype,
                (EmittedCapabilityFile("synthetic.txt", b"structural-only"),),
                (("xla_dump_to", "/synthetic-only-stage"),),
            )
            for dtype in CAPABILITY_DTYPES
        ),
    )


def _topology() -> tuple[TopologyPropertyObservation, ...]:
    return tuple(
        TopologyPropertyObservation(fact_id, runtime_property, False, None)
        for fact_id, runtime_property in TOPOLOGY_RUNTIME_PROPERTIES
    )


def _synthetic_capture() -> CapturedCapabilityEvidence:
    assessment = _assessment()
    device = assessment.device
    collector = CapabilityPayloadCollector()
    observations: dict[str, Any] = {
        "target_identity": {
            "scheme": device.target_identity_scheme,
            "value": device.target_identity_value,
        },
        "runtime_device_id": device.runtime_device_id,
        "storage_device_id": device.storage_device_id,
        "runtime_device_kind": device.runtime_device_kind,
        "dtype_observations": [
            {**executed_dtype_document(row, collector), "storage_witness_passed": True}
            for row in assessment.dtypes
        ],
    }
    roster_bytes = b'[{"fixture_id":"synthetic"}]'
    roster_path = collector.retain(roster_bytes)
    roster_sha256 = hashlib.sha256(roster_bytes).hexdigest()
    document_bytes = rfc8785.dumps(
        cast(
            Any,
            {
                "observations": observations,
                "library_observations": [
                    {
                        "dtype": dtype,
                        "library_accelerated": False,
                        "observation_scope": "executed_shape_limited_2x2_probe",
                    }
                    for dtype in ("bf16", "fp32")
                ],
                "topology_queries": list(topology_query_documents(_topology())),
                "producer_identity_sha256": "a1" * 32,
                "prepared_build_roster": {
                    "path": roster_path,
                    "sha256": roster_sha256,
                    "byte_count": str(len(roster_bytes)),
                },
                "prepared_training_state_residency": [],
                "resident_forward_sequence": [],
                "structural_only": True,
            },
        )
    )
    return CapturedCapabilityEvidence(document_bytes, collector.snapshot())


class WhenPrivateCapabilityBytesRetainOnlyExecutedObservations:
    def should_encode_the_full_raw_denominator_without_predicate_or_route_inference(self) -> None:
        # Given: explicitly synthetic, complete native observation records.
        assessment = _assessment()
        collector = CapabilityPayloadCollector()

        # When: executed_dtype_document serializes each dtype record and detaches emitted files.
        rows = [
            capability_evidence.executed_dtype_document(observed, collector)
            for observed in assessment.dtypes
        ]
        payloads = collector.snapshot()
        payload = rfc8785.dumps(cast(Any, {"dtype_observations": rows}))

        # Then: bytes are RFC8785 without embedded base64 and sidecars hold exact file bytes.
        assert not payload.startswith(b"\n") and not payload.endswith(b"\n")
        assert b"payload_base64" not in payload
        require_matching_capability_payloads(payload, payloads)
        for row, observed in zip(rows, assessment.dtypes, strict=True):
            assert set(row) == {
                "dtype",
                "result_dtype",
                "output_words",
                "compiler_text",
                "compiler_text_sha256",
                "compiler_options",
                "emitted_files",
            }
            assert row["dtype"] == observed.dtype.value
            assert row["result_dtype"] == observed.result_dtype.value
            assert row["output_words"] == list(observed.output_words)
            assert row["compiler_text"] == observed.compiler_text
            assert (
                row["compiler_text_sha256"]
                == hashlib.sha256(observed.compiler_text.encode("utf-8")).hexdigest()
            )
            assert row["compiler_options"] == [list(item) for item in observed.compiler_options]
            assert row["emitted_files"] == [
                {
                    "name": file.name,
                    "path": f"payloads/{file.sha256}",
                    "byte_count": str(len(file.payload)),
                    "sha256": file.sha256,
                }
                for file in observed.emitted_files
            ]
            for file in observed.emitted_files:
                assert payloads[f"payloads/{file.sha256}"] == file.payload

    def should_reject_an_invalid_selected_device_in_a_direct_assessment_record(self) -> None:
        # Given: correctly typed records, but a crossed selected storage ordinal.
        valid = _assessment()
        # When: direct DTO construction would otherwise bypass observation-field checks.
        with pytest.raises(CapabilityTargetNotObservedError, match="differs from hip_gpu0"):
            replace(valid, device=replace(valid.device, storage_device_id=1))
        # Then: the unchanged valid record still retains its selected device and serializes cleanly.
        collector = CapabilityPayloadCollector()
        row = capability_evidence.executed_dtype_document(valid.dtypes[0], collector)
        assert valid.device.runtime_device_id == valid.device.storage_device_id == 0
        assert row["dtype"] == valid.dtypes[0].dtype.value


class WhenCapabilityPayloadsAreValidated:
    def should_deduplicate_exact_payloads_and_refuse_empty_collision_or_mismatched_references(
        self,
    ) -> None:
        # Given: one checksum-addressed payload and mismatched JSON/payload reference fixtures.
        collector = CapabilityPayloadCollector()
        sample = b"structural-capability-payload"
        digest = hashlib.sha256(sample).hexdigest()
        first_path = collector.retain(sample)
        second_path = collector.retain(sample)
        payloads = collector.snapshot()
        valid_doc = json.dumps(
            {"item": {"path": first_path, "sha256": digest, "byte_count": str(len(sample))}}
        ).encode()
        wrong_size_doc = json.dumps(
            {"item": {"path": first_path, "sha256": digest, "byte_count": "1"}}
        ).encode()
        wrong_digest_doc = json.dumps(
            {"item": {"path": first_path, "sha256": "0" * 64, "byte_count": str(len(sample))}}
        ).encode()
        non_string_meta_doc = json.dumps(
            {"item": {"path": first_path, "sha256": 123, "byte_count": str(len(sample))}}
        ).encode()
        conflicting_dup_doc = json.dumps(
            {
                "first": {"path": first_path, "sha256": digest, "byte_count": str(len(sample))},
                "second": {"path": first_path, "sha256": digest, "byte_count": "1"},
            }
        ).encode()
        extra_bytes = b"unreferenced"
        extra_path = f"payloads/{hashlib.sha256(extra_bytes).hexdigest()}"

        # When: validating deduplicated payloads against matching, missing, extra, or drifted refs.
        require_matching_capability_payloads(valid_doc, payloads)

        # Then: matching payloads pass while bad paths, empty bytes, drift, and collisions refuse.
        assert first_path == second_path == f"payloads/{digest}"
        with pytest.raises(ValueError, match="disagrees with its sha256 digest"):
            require_payload_reference("payloads/bad", sample)
        with pytest.raises(ValueError, match="nonempty exact bytes"):
            require_payload_reference(first_path, b"")
        with pytest.raises(ValueError, match="nonempty exact bytes"):
            collector.retain(b"")
        with pytest.raises(ValueError, match="references disagree with staged payloads"):
            require_matching_capability_payloads(valid_doc, {})
        with pytest.raises(ValueError, match="references disagree with staged payloads"):
            require_matching_capability_payloads(valid_doc, {**payloads, extra_path: extra_bytes})
        for bad_doc in (wrong_size_doc, wrong_digest_doc, non_string_meta_doc, conflicting_dup_doc):
            with pytest.raises(ValueError, match="metadata disagrees with staged payload"):
                require_matching_capability_payloads(bad_doc, payloads)
        with patch.object(hashlib, "sha256") as fake_hash:
            fake_hash.return_value.hexdigest.return_value = "a" * 64
            collision = CapabilityPayloadCollector()
            collision.retain(b"first")
            with pytest.raises(ValueError, match="collided on one sha256"):
                collision.retain(b"second")

    @pytest.mark.parametrize(
        "fault,expected_message",
        (
            pytest.param("wrong-checksum", "sha256 differs", id="wrong-checksum"),
            pytest.param("wrong-size", "byte count differs", id="wrong-size"),
            pytest.param("wrong-device-key", "device key differs", id="wrong-device-key"),
            pytest.param("noncanonical-json", "canonical object bytes", id="noncanonical-json"),
        ),
    )
    def should_refuse_evidence_file_integrity_faults_through_ordinary_admission(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fault: str,
        expected_message: str,
    ) -> None:
        # Given: a valid JAX capability capture mutated on one evidence-file integrity rule.
        monkeypatch.setattr(
            public_capabilities,
            "capture_public_observations",
            lambda _anchor, _route: _synthetic_capture(),
        )
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        base = public_capabilities.capture_public_capabilities(
            anchor, JAX_GPU_ROUTE, "outputs/capability.json", ("structural-only",)
        )
        evidence = base.evidence
        capabilities = json.loads(json.dumps(base.capabilities))
        runtime_ref = next(
            row["evidence_reference"]
            for row in capabilities["predicate_rows"]
            if row["evidence_reference"] is not None
            and row["evidence_reference"]["provenance_class"] == "runtime_query"
        )
        if fault == "wrong-checksum":
            runtime_ref["evidence_sha256"] = "0" * 64
        elif fault == "wrong-size":
            runtime_ref["evidence_byte_count"] = "1"
        elif fault == "wrong-device-key":
            runtime_ref["executed_device_identity"]["device_id"] = "foreign_gpu"
        else:
            evidence = json.dumps(json.loads(evidence), indent=2).encode("utf-8")
        tampered = PublicCapabilityCapture(
            evidence=evidence, capabilities=capabilities, payloads=base.payloads
        )
        monkeypatch.setattr(
            _capability_admission,
            "capture_public_capabilities",
            lambda _anchor, _route, _path, _argv: tampered,
        )
        request = _capability_request(tmp_path)

        # When: JAX ordinary capability admission checks evidence integrity before publishing.
        result = execute_ordinary_operation(
            request.canonical_json, tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: admission refuses with a failure report and writes no capability artifact.
        assert result.exit_code == 1 and result.status == "failed" and result.outputs == ()
        assert result.error is not None and expected_message in result.error.message
        assert not (tmp_path / "outputs/capability.json").exists()

    def should_refuse_incomplete_second_evidence_reference_through_ordinary_admission(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: two boolean runtime-query predicate rows plus an unclaimed row, where row 1 is
        # valid and row 2 retains provenance_class and device identity without byte count or sha256.
        monkeypatch.setattr(
            public_capabilities,
            "capture_public_observations",
            lambda _anchor, _route: _synthetic_capture(),
        )
        anchor = jax_backend.admit_host_array(np.zeros((1,), dtype=np.float32))
        base = public_capabilities.capture_public_capabilities(
            anchor, JAX_GPU_ROUTE, "outputs/capability.json", ("structural-only",)
        )
        capabilities = json.loads(json.dumps(base.capabilities))
        runtime_rows = [
            row
            for row in capabilities["predicate_rows"]
            if type(row["predicate_value"]) is bool
            and row["evidence_reference"] is not None
            and row["evidence_reference"]["provenance_class"] == "runtime_query"
        ]
        unclaimed_row = next(
            row
            for row in capabilities["predicate_rows"]
            if row["predicate_value"] == "not_claimed" and row["evidence_reference"] is None
        )
        assert len(runtime_rows) >= 2
        capabilities["predicate_rows"] = [runtime_rows[0], runtime_rows[1], unclaimed_row]
        complete_capture = PublicCapabilityCapture(
            evidence=base.evidence,
            capabilities=json.loads(json.dumps(capabilities)),
            payloads=base.payloads,
        )
        second_ref = capabilities["predicate_rows"][1]["evidence_reference"]
        second_ref.pop("evidence_byte_count")
        second_ref.pop("evidence_sha256")
        incomplete_capture = PublicCapabilityCapture(
            evidence=base.evidence, capabilities=capabilities, payloads=base.payloads
        )
        complete_dir = tmp_path / "complete"
        incomplete_dir = tmp_path / "incomplete"
        complete_dir.mkdir()
        incomplete_dir.mkdir()

        # When: both captures pass through public ordinary capability admission.
        monkeypatch.setattr(
            _capability_admission,
            "capture_public_capabilities",
            lambda _anchor, _route, _path, _argv: complete_capture,
        )
        complete_result = execute_ordinary_operation(
            _capability_request(complete_dir).canonical_json,
            complete_dir,
            complete_dir / "outputs/report.json",
        )
        monkeypatch.setattr(
            _capability_admission,
            "capture_public_capabilities",
            lambda _anchor, _route, _path, _argv: incomplete_capture,
        )
        incomplete_result = execute_ordinary_operation(
            _capability_request(incomplete_dir).canonical_json,
            incomplete_dir,
            incomplete_dir / "outputs/report.json",
        )

        # Then: complete two-row + unclaimed projection publishes, while the incomplete second row
        # is refused with no published evidence or capability payload.
        assert complete_result.exit_code == 0 and complete_result.status == "success"
        assert (complete_dir / "outputs/capability.json").is_file()
        assert incomplete_result.exit_code == 1 and incomplete_result.status == "failed"
        assert incomplete_result.outputs == () and incomplete_result.capabilities is None
        assert incomplete_result.error is not None
        assert "byte count differs" in incomplete_result.error.message
        assert not (incomplete_dir / "outputs/capability.json").exists()
