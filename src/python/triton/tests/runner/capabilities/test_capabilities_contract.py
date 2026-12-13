"""Given/When/Then contract for python_triton's PROTOCOL-001 ``capabilities`` verb.

Without an executable route device the target identity cannot be observed, so the answer is the
registered target-identity capability refusal (exit 5), never success rows guessed from a name.
With an executable device (here a synthetic engine snapshot) the result is the exact five-field
envelope whose dtype rows, predicate rows and evidence pointers agree.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final, cast

import pytest
import rfc8785
import torch
from kamerton_canonical.runner.protocol.report_records import serialize_report
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference

from kamerton_triton.engine.capability.capability_identity import (
    CapabilityEvidenceArtifact,
    CapabilitySnapshotError,
)
from kamerton_triton.engine.capability.capability_query import _compose_capability_snapshot
from kamerton_triton.runner.capabilities._capability_projection import (
    PREDICATE_FALSE_REASONS,
    CapabilityProjectionError,
    EvidencePublication,
    capabilities_document,
    verify_advertisement_joins,
    verify_resident_forward_advertisement,
)
from kamerton_triton.runner.capabilities._training_residency import training_state_residency_rows
from kamerton_triton.runner.capabilities.ordinary_capabilities import execute_capabilities
from tests.runner.capabilities.capability_test_support import (
    PRODUCER_IDENTITY,
    capabilities_request,
    capability_observations,
    resolve_pointer,
)
from tests.runner.capabilities.proven_capability_test_support import proven_capability_snapshot

_CONTRACT: Final = "kamerton:engine_protocol:1.0"


def should_refuse_resident_advertisement_when_the_executed_predicate_is_nonaffirmative() -> None:
    # Given: an executed nonaffirmative observation retained independently of its rendered row.
    observed: list[dict[str, object]] = [{"resolved_execution": {}, "status": "not_started"}]
    evidence = rfc8785.dumps(cast(Any, {"resident_forward_sequence": observed}))
    document: dict[str, object] = {"resident_forward_sequence": copy.deepcopy(observed)}
    verify_resident_forward_advertisement(document, evidence)
    # When: the result is planted to claim implementation instead.
    document["resident_forward_sequence"] = [{"resolved_execution": {}, "status": "implemented"}]
    # Then: the source flag cannot replace an actual successful owner predicate.
    with pytest.raises(CapabilityProjectionError, match="executed probe"):
        verify_resident_forward_advertisement(document, evidence)


def should_refuse_evidence_tampering_when_authenticated_resident_observation_changes() -> None:
    # Given: Executed structural observations participate in the full artifact identity.
    snapshot = _compose_capability_snapshot(
        capability_observations(),
        PRODUCER_IDENTITY,
        resident_forward_sequence=training_state_residency_rows(),
    )
    original = snapshot.evidence_artifact
    document = json.loads(original.canonical_bytes)
    # When: Both the resident row and any later advertised row could be changed together.
    document["resident_forward_sequence"][0]["status"] = "not_started"
    tampered = rfc8785.dumps(document)
    # Then: The original authenticated assessment identity still refuses the altered bytes.
    with pytest.raises(CapabilitySnapshotError, match="assessment material identity mismatched"):
        CapabilityEvidenceArtifact(tampered, original.assessment_identity, PRODUCER_IDENTITY)


_TARGET_PREDICATE: Final = "python_triton.gpu_triton.project_owned_triton.target_identity_observed"
_EVIDENCE_FIELDS: Final = {
    "provenance_class",
    "evidence_path",
    "evidence_media_type",
    "evidence_byte_count",
    "evidence_sha256",
    "evidence_json_pointer",
    "producer_argv",
    "producer_exit_code",
    "producer_identity_sha256",
    "query_id",
    "executed_device_identity",
}
_DEVICE_ROW_FIELDS: Final = {
    "engine_id",
    "backend_id",
    "provider_id",
    "device_id",
    "target_identity",
    "topology",
    "dtype_capabilities",
    "instruction_routes",
}
_PREDICATE_ROW_FIELDS: Final = {
    "engine_id",
    "backend_id",
    "provider_id",
    "device_id",
    "target_identity",
    "predicate_id",
    "predicate_value",
    "evidence_reference",
}


def _run_without_devices(directory: Path, document: dict[str, object]) -> bytes:
    (directory / "request.json").write_text(json.dumps(document))
    hidden = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "kamerton_triton.runner",
            "capabilities",
            "--request",
            str(directory / "request.json"),
            "--report",
            str(directory / "outputs/report.json"),
        ],
        env={**os.environ, **hidden, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert (result.returncode, result.stdout, result.stderr) == (5, b"", b"")
    return (directory / "outputs/report.json").read_bytes()


class WhenTheRouteDeviceCannotBeObserved:
    def should_refuse_under_the_target_identity_predicate_when_no_device_is_visible(
        self, tmp_path: Path
    ) -> None:
        # Given: an admissible capabilities request and a process that can see no device
        document = capabilities_request(tmp_path)

        # When: the process entry answers the registered capabilities verb
        report = json.loads(_run_without_devices(tmp_path, document))

        # Then: the predicate-linked refusal names the false target-identity predicate only
        assert (report["status"], report["exit_code"]) == ("capability_refused", 5)
        assert report["refusal"]["reason_code"] == "target_identity_not_observed"
        assert report["refusal"]["capability_predicate_id"] == _TARGET_PREDICATE
        assert report["refusal"]["predicate_value"] is False
        assert report["refusal"]["explanation"].strip()
        assert report["error"] is None and report["capabilities"] is None
        assert report["outputs"] == [] and report["inputs"] == []
        assert report["requested_execution"] == document["requested_execution"]
        assert report["resolved_execution"]["device_id"] == "hip_gpu0"
        assert [path.name for path in (tmp_path / "outputs").iterdir()] == ["report.json"]

    def should_publish_identical_refusal_bytes_when_the_native_api_is_asked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: byte-identical requests and a native runtime that exposes no HIP device
        process_directory, native_directory = tmp_path / "process", tmp_path / "native"
        process_directory.mkdir()
        native_directory.mkdir()
        document = capabilities_request(process_directory)
        monkeypatch.setattr(torch.version, "hip", None)

        # When: the process entry and the language-native API answer the same request
        process_bytes = _run_without_devices(process_directory, document)
        native = execute_capabilities(
            json.dumps(document).encode(),
            native_directory,
            native_directory / "outputs/report.json",
            request_file_name="request.json",
        )

        # Then: both commit the identical refusal report bytes
        assert serialize_report(native) == process_bytes
        assert (native_directory / "outputs/report.json").read_bytes() == process_bytes


class WhenACapabilitiesRequestBreaksItsRules:
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            pytest.param("configuration", {"model_configuration": {}}, id="nonempty_config"),
            pytest.param("allow_substitution", True, id="substitution_allowed"),
            pytest.param("expected_outputs", [], id="no_evidence_output"),
            pytest.param("contract_id", "kamerton:engine_protocol:2.0", id="contract"),
        ],
    )
    def should_answer_usage_without_device_work_when_a_request_rule_fails(
        self, tmp_path: Path, field: str, value: object
    ) -> None:
        # Given: an otherwise admissible request that breaks one capabilities request rule
        document = dict(capabilities_request(tmp_path), **{field: value})

        # When: the native capabilities route admits it
        report = execute_capabilities(
            json.dumps(document).encode(),
            tmp_path,
            tmp_path / "outputs/report.json",
            request_file_name="request.json",
        )

        # Then: this is a usage error; nothing is refused, advertised or published
        assert (report.status, report.exit_code) == ("usage_or_configuration_error", 2)
        assert report.refusal is None and report.capabilities is None and report.outputs == ()

    def should_answer_usage_when_the_request_names_another_engine_route(
        self, tmp_path: Path
    ) -> None:
        # Given: a request whose requested execution names a different engine identity
        document = capabilities_request(tmp_path)
        execution = dict(cast(dict[str, str], document["requested_execution"]))
        document["requested_execution"] = dict(execution, engine_id="rust_educational")

        # When: the native capabilities route admits it
        report = execute_capabilities(
            json.dumps(document).encode(),
            tmp_path,
            tmp_path / "outputs/report.json",
            request_file_name="request.json",
        )

        # Then: capabilities for another engine's route are never answered by this engine
        assert (report.status, report.exit_code) == ("usage_or_configuration_error", 2)


_EVIDENCE_PATH: Final = "outputs/capability_evidence.json"
_DEVICE_KEY_FIELDS: Final = (
    "engine_id",
    "backend_id",
    "provider_id",
    "device_id",
    "target_identity",
)
_SHARED_MEMORY_PREDICATE: Final = (
    "python_triton.gpu_triton.project_owned_triton.software_managed_shared_memory_route_present"
)
_PRODUCER_ARGV: Final = (
    "kamerton-engine-python_triton",
    "capabilities",
    "--request",
    "request.json",
    "--report",
    "outputs/report.json",
)

type _Document = dict[str, object]


def _projection() -> tuple[_Document, bytes]:
    snapshot = proven_capability_snapshot()
    artifact = snapshot.evidence_artifact.canonical_bytes
    reference = RequestArtifactReference(
        name="capability_evidence",
        contract_id=_CONTRACT,
        media_type="application/json",
        path=_EVIDENCE_PATH,
        byte_count=str(len(artifact)),
        sha256=hashlib.sha256(artifact).hexdigest(),
    )
    publication = EvidencePublication(reference, _PRODUCER_ARGV, PRODUCER_IDENTITY)
    return capabilities_document(snapshot, publication), artifact


def _device_row(document: _Document) -> _Document:
    (device_row,) = cast(list[_Document], document["device_rows"])
    return device_row


class WhenAnExecutableSnapshotIsProjected:
    def should_emit_the_exact_envelope_rows_and_observed_identity(self) -> None:
        # Given: one engine snapshot composed from executed (synthetic) device observations
        # When: the runner projects it into the PROTOCOL-001 capabilities result
        document, _artifact = _projection()

        # Then: the five-field document binds the roster, residency and observed device identity
        assert set(document) == {
            "dtype_denominator_id",
            "device_rows",
            "predicate_rows",
            "selftest_fixture_roster_sha256",
            "training_state_residency",
            "repeatability",
        }
        assert document["dtype_denominator_id"] == _CONTRACT
        device_row = _device_row(document)
        assert set(device_row) == _DEVICE_ROW_FIELDS
        observed = {"scheme": "torch_gcn_arch_name", "value": "gfx-test"}
        assert device_row["target_identity"] == observed
        dtype_rows = cast(list[_Document], device_row["dtype_capabilities"])
        assert [row["dtype"] for row in dtype_rows] == ["bf16", "fp32"]
        assert all(row["library_accelerated"] is False for row in dtype_rows)
        topology = cast(_Document, device_row["topology"])
        assert list(topology) == [
            "compute_unit_count",
            "wave_width",
            "cache_hierarchy",
            "shared_memory_size",
        ]

    def should_resolve_every_predicate_row_to_its_exact_evidence_value(self) -> None:
        # Given: the projected result and the retained canonical evidence bytes
        document, artifact = _projection()
        evidence = cast(_Document, json.loads(artifact))

        # When: each predicate row's evidence pointer is resolved inside that artifact
        rows = cast(list[_Document], document["predicate_rows"])
        references = [cast(_Document, row["evidence_reference"]) for row in rows]
        resolved = [
            resolve_pointer(evidence, str(item["evidence_json_pointer"])) for item in references
        ]

        # Then: all registered predicates appear once, sorted, and match their evidence exactly
        assert [row["predicate_id"] for row in rows] == sorted(PREDICATE_FALSE_REASONS)
        assert all(set(row) == _PREDICATE_ROW_FIELDS for row in rows)
        assert resolved == [row["predicate_value"] for row in rows]
        target = next(row for row in rows if row["predicate_id"] == _TARGET_PREDICATE)
        assert target["predicate_value"] is True

    def should_bind_every_evidence_reference_to_the_published_artifact_and_device(self) -> None:
        # Given: the projected result and the exact evidence bytes it will publish
        document, artifact = _projection()
        device_row = _device_row(document)
        expected = {
            "provenance_class": "runtime_query",
            "evidence_path": _EVIDENCE_PATH,
            "evidence_media_type": "application/json",
            "evidence_byte_count": str(len(artifact)),
            "evidence_sha256": hashlib.sha256(artifact).hexdigest(),
            "producer_argv": list(_PRODUCER_ARGV),
            "producer_exit_code": 0,
            "producer_identity_sha256": PRODUCER_IDENTITY,
            "query_id": json.loads(artifact)["assessment_identity"],
            "executed_device_identity": {key: device_row[key] for key in _DEVICE_KEY_FIELDS},
        }

        # When: the runtime-query evidence reference of every predicate row is read
        references = [
            cast(_Document, row["evidence_reference"])
            for row in cast(list[_Document], document["predicate_rows"])
        ]

        # Then: each names the same bytes, producer, executed device and assessment identity
        assert all(set(item) == _EVIDENCE_FIELDS for item in references)
        assert [
            {key: value for key, value in item.items() if key != "evidence_json_pointer"}
            for item in references
        ] == [expected] * len(references)


def _claim_matrix_core_from_a_name(document: _Document) -> None:
    # What an architecture-name inference would advertise; the executed predicate is false.
    rows = cast(list[_Document], _device_row(document)["dtype_capabilities"])
    rows[0]["native_matrix_core_on_this_device"] = True


def _swap_route_reason(document: _Document) -> None:
    routes = cast(list[_Document], _device_row(document)["instruction_routes"])
    cast(_Document, routes[0]["native_matrix_tile_shapes"])["reason_code"] = "dtype_not_present"


def _drop_predicate_row(document: _Document) -> None:
    cast(list[_Document], document["predicate_rows"]).pop()


def _exclude_shared_memory_by_a_true_predicate(document: _Document) -> None:
    topology = cast(_Document, _device_row(document)["topology"])
    topology["shared_memory_size"] = {
        "slot_state": "not_applicable",
        "reason_code": "software_managed_shared_memory_route_not_supported",
        "route_predicate": {
            "predicate_id": _SHARED_MEMORY_PREDICATE,
            "predicate_value": False,
        },
    }


class WhenTheAdvertisementJoinsAreContradicted:
    @pytest.mark.parametrize(
        "contradict",
        [
            pytest.param(_claim_matrix_core_from_a_name, id="name_inferred_matrix_claim"),
            pytest.param(_swap_route_reason, id="route_reason_swapped"),
            pytest.param(_drop_predicate_row, id="predicate_row_dropped"),
            pytest.param(_exclude_shared_memory_by_a_true_predicate, id="topology_true_row"),
        ],
    )
    def should_refuse_to_project_when_advertisement_and_predicates_disagree(
        self, contradict: Callable[[_Document], None]
    ) -> None:
        # Given: a valid projection with one advertisement contradiction injected
        document = copy.deepcopy(_projection()[0])
        verify_advertisement_joins(copy.deepcopy(document))
        contradict(document)

        # When: the join verifier checks the contradicted result
        with pytest.raises(CapabilityProjectionError) as refused:
            verify_advertisement_joins(document)

        # Then: the result is refused with a stated reason, never published
        assert str(refused.value)

    @pytest.mark.parametrize(
        "fault,expected_message",
        [
            pytest.param(
                "wrong-checksum", "differs from the snapshot artifact", id="wrong-checksum"
            ),
            pytest.param("wrong-size", "differs from the snapshot artifact", id="wrong-size"),
            pytest.param("wrong-device-key", "device key differs", id="wrong-device-key"),
            pytest.param("noncanonical-json", "canonical object bytes", id="noncanonical-json"),
        ],
    )
    def should_refuse_evidence_file_integrity_faults_during_projection(
        self, fault: str, expected_message: str
    ) -> None:
        # Given: a Triton capability snapshot and publication mutated on one evidence-file rule
        snapshot = proven_capability_snapshot()
        artifact = snapshot.evidence_artifact
        payload = artifact.canonical_bytes
        if fault == "noncanonical-json":
            payload = json.dumps(json.loads(payload), indent=2).encode("utf-8")
            object.__setattr__(artifact, "canonical_bytes", payload)
        elif fault == "wrong-device-key":
            doc = json.loads(payload)
            doc["device_key"]["device_id"] = "foreign_gpu"
            payload = rfc8785.dumps(doc)
            object.__setattr__(artifact, "canonical_bytes", payload)
        reference = RequestArtifactReference(
            name="capability_evidence",
            contract_id=_CONTRACT,
            media_type="application/json",
            path=_EVIDENCE_PATH,
            byte_count="1" if fault == "wrong-size" else str(len(payload)),
            sha256="0" * 64 if fault == "wrong-checksum" else hashlib.sha256(payload).hexdigest(),
        )
        publication = EvidencePublication(reference, _PRODUCER_ARGV, PRODUCER_IDENTITY)

        # When: Triton capability projection authenticates the evidence artifact and publication
        with pytest.raises(CapabilityProjectionError, match=expected_message) as refused:
            capabilities_document(snapshot, publication)

        # Then: every checksum, size, device-key, and canonical-JSON fault fails closed
        assert expected_message in str(refused.value)
