"""Security and retention tests for capability evidence sidecar payloads."""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from benchmark_capability_answer_support import write_capability_bundle
from benchmark_fake_engine import fake_capability_fixture
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_admission import verified_capabilities
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.capability_payloads import (
    PAYLOAD_DIRECTORY,
    capability_payload_paths,
    verify_capability_payloads,
)


def _write_sidecar(outputs: Path, payload: bytes) -> JsonObject:
    payloads = outputs / PAYLOAD_DIRECTORY
    payloads.mkdir(exist_ok=True)
    digest = sha256_bytes(payload)
    (payloads / digest).write_bytes(payload)
    return {
        "path": f"{PAYLOAD_DIRECTORY}/{digest}",
        "byte_count": str(len(payload)),
        "sha256": digest,
    }


def _write_dotnet_capability_bundle(root: Path) -> tuple[JsonObject, JsonObject, JsonObject]:
    capabilities, evidence = fake_capability_fixture()
    execution: JsonObject = {
        "engine_id": "dotnet_educational",
        "backend_id": "cpu_scalar",
        "provider_id": "project_owned_scalar",
        "device_id": "host_cpu",
        "target_id": "cpu",
        "configuration_id": "dotnet_educational_cpu_scalar_fp32",
        "compute_dtype": "fp32",
        "storage_dtype": "fp32",
        "accumulation_dtype": "fp32",
        "master_dtype": "fp32",
        "materialization_permission": "forbid",
    }
    binding, request = write_capability_bundle(root, capabilities, evidence, execution)
    return execution, binding, request


def test_should_verify_declared_schema_sidecars_and_retain_in_bundle_manifest_when_stored(
    tmp_path: Path,
) -> None:
    # Given: a capability bundle with roster, dtype emitted file, and library program sidecars.
    outputs = tmp_path / "capabilities/outputs"
    outputs.mkdir(parents=True)
    roster_ref = _write_sidecar(outputs, b'{"routes":2}\n')
    emitted_ref = _write_sidecar(outputs, b"HLO module body")
    library_ref = _write_sidecar(outputs, b"library HLO body")
    evidence: JsonObject = {
        "producer_identity_sha256": "a" * 64,
        "prepared_build_roster": roster_ref,
        "observations": {
            "dtype_observations": [
                {"dtype": "bf16", "missing_proof": "synthetic missing proof"},
                {"emitted_files": [{"name": "a.hlo", **emitted_ref}]},
            ]
        },
        "library_observations": [
            {"dtype": "bf16", "missing_proof": "no vendor call"},
            {
                "executed_program": {
                    "emitted_files": [
                        {"name": "lib.hlo", **library_ref},
                        {"name": "shared.hlo", **emitted_ref},
                    ]
                }
            },
        ],
    }
    evidence_path = outputs / "capability.json"
    evidence_path.write_bytes(canonical_json_bytes(evidence))
    empty_outputs = tmp_path / "empty-outputs"
    empty_outputs.mkdir()

    # When: verifying declared sidecars, scanning the bundle root, and checking a slot-free doc.
    verify_capability_payloads(evidence_path, evidence)
    verify_capability_payloads(
        empty_outputs / "capability.json", {"schema": "kamerton.dotnet_capability_evidence/v1"}
    )
    manifest_paths = sorted(
        str(file_record(tmp_path, path)["path"]) for path in tmp_path.rglob("*") if path.is_file()
    )

    # Then: every declared sidecar verifies cleanly and is retained by the bundle root walk.
    expected_sidecars = sorted(
        f"capabilities/outputs/payloads/{ref['sha256']}"
        for ref in (roster_ref, emitted_ref, library_ref)
    )
    assert manifest_paths == sorted(["capabilities/outputs/capability.json", *expected_sidecars])
    assert capability_payload_paths(outputs) == [tmp_path / rel for rel in expected_sidecars]
    assert capability_payload_paths(empty_outputs) == []


def test_should_refuse_payload_defect_when_verified_capabilities_authenticates_bundle(
    tmp_path: Path,
) -> None:
    # Given: a complete capability bundle with an unreferenced file planted in outputs/payloads.
    execution, binding, _request = _write_dotnet_capability_bundle(tmp_path)
    assert verified_capabilities(tmp_path, execution, binding) is not None
    payloads = tmp_path / "capabilities/outputs/payloads"
    payloads.mkdir()
    (payloads / ("0" * 64)).write_bytes(b"unreferenced")

    # When: authenticating the bundle through the live verified_capabilities entry point.
    with pytest.raises(BenchmarkError, match="unreferenced capability payload file") as refused:
        verified_capabilities(tmp_path, execution, binding)

    # Then: verified_capabilities enforces verify_capability_payloads and refuses the stray file.
    assert refused.value.code == "BENCH_CAPABILITY_PAYLOAD"


def test_should_refuse_missing_extra_or_unreadable_payload_directories_when_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a capability evidence document referencing one detached payload sidecar.
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    evidence_path = outputs / "capability.json"
    payload = b"capability-binary-body"
    digest = sha256_bytes(payload)
    evidence: JsonObject = {
        "prepared_build_roster": {
            "path": f"payloads/{digest}",
            "byte_count": str(len(payload)),
            "sha256": digest,
        }
    }

    # When: planting missing dir, symlinked outputs/payloads dirs, missing/extra files, scandir err.
    with pytest.raises(BenchmarkError, match="directory is missing") as missing_dir:
        verify_capability_payloads(evidence_path, evidence)
    linked_outputs = tmp_path / "linked-outputs"
    linked_outputs.symlink_to(outputs)
    with pytest.raises(BenchmarkError, match="outputs directory is unreadable") as linked_out_err:
        verify_capability_payloads(linked_outputs / "capability.json", evidence)

    outside_dir = tmp_path / "outside-payloads"
    outside_dir.mkdir()
    (outputs / PAYLOAD_DIRECTORY).symlink_to(outside_dir)
    with pytest.raises(BenchmarkError, match="payload directory is unreadable") as linked_dir_err:
        verify_capability_payloads(evidence_path, evidence)
    with pytest.raises(BenchmarkError, match="payload directory is unreadable") as list_linked_err:
        capability_payload_paths(outputs)
    (outputs / PAYLOAD_DIRECTORY).unlink()

    payloads = outputs / PAYLOAD_DIRECTORY
    payloads.mkdir()
    with pytest.raises(BenchmarkError, match="missing capability payload file") as missing_file:
        verify_capability_payloads(evidence_path, evidence)

    (payloads / digest).write_bytes(payload)
    (payloads / ("0" * 64)).write_bytes(b"extra")
    with pytest.raises(BenchmarkError, match="unreferenced capability payload file") as extra_file:
        verify_capability_payloads(evidence_path, evidence)

    def fail_scandir(_path: object) -> object:
        raise OSError(errno.EIO, "synthetic directory listing failure")

    monkeypatch.setattr(os, "scandir", fail_scandir)
    with pytest.raises(
        BenchmarkError, match="capability payload directory listing failed"
    ) as scandir_err:
        verify_capability_payloads(evidence_path, evidence)

    # Then: every missing, extra, symlinked, and unreadable directory defect fails closed.
    for failure in (
        missing_dir,
        linked_out_err,
        linked_dir_err,
        list_linked_err,
        missing_file,
        extra_file,
        scandir_err,
    ):
        assert failure.value.code == "BENCH_CAPABILITY_PAYLOAD"


def test_should_refuse_mismatched_oversize_fifo_hardlink_or_symlink_payload_files_when_verified(
    tmp_path: Path,
) -> None:
    # Given: a capability evidence document with one valid on-disk sidecar file.
    outputs = tmp_path / "outputs"
    payloads = outputs / PAYLOAD_DIRECTORY
    payloads.mkdir(parents=True)
    evidence_path = outputs / "capability.json"
    payload = b"capability-binary-body"
    digest = sha256_bytes(payload)
    sidecar = payloads / digest
    evidence: JsonObject = {
        "prepared_build_roster": {
            "path": f"payloads/{digest}",
            "byte_count": str(len(payload)),
            "sha256": digest,
        }
    }

    # When: planting same-length digest, size, budget, hard-link, FIFO, and symlink faults.
    sidecar.write_bytes(b"CAPABILITY-BINARY-BODY")
    with pytest.raises(BenchmarkError, match="digest differs") as same_len_err:
        verify_capability_payloads(evidence_path, evidence)
    sidecar.write_bytes(b"short")
    with pytest.raises(BenchmarkError, match="size differs") as size_err:
        verify_capability_payloads(evidence_path, evidence)

    sidecar.write_bytes(b"")
    os.truncate(sidecar, MAXIMUM_JSON_BYTES + 1)
    with pytest.raises(BenchmarkError, match="capability payload exceeds byte budget") as disk_cap:
        verify_capability_payloads(evidence_path, evidence)

    sidecar.write_bytes(payload)
    alias = tmp_path / "hardlink-alias"
    os.link(sidecar, alias)
    with pytest.raises(BenchmarkError, match="single-link regular file") as hardlink_err:
        verify_capability_payloads(evidence_path, evidence)
    alias.unlink()

    sidecar.unlink()
    os.mkfifo(sidecar)
    with pytest.raises(BenchmarkError, match="single-link regular file") as fifo_err:
        verify_capability_payloads(evidence_path, evidence)

    sidecar.unlink()
    outside_file = tmp_path / "outside.bin"
    outside_file.write_bytes(payload)
    sidecar.symlink_to(outside_file)
    with pytest.raises(BenchmarkError, match="file is unreadable") as symlink_file:
        verify_capability_payloads(evidence_path, evidence)

    # Then: every digest/size/budget mismatch and hostile file node fails closed.
    for failure in (same_len_err, size_err, disk_cap, hardlink_err, fifo_err, symlink_file):
        assert failure.value.code == "BENCH_CAPABILITY_PAYLOAD"


_SAMPLE_DIGEST = sha256_bytes(b"abc")
_SAMPLE_PATH = f"payloads/{_SAMPLE_DIGEST}"


def _ref(
    path: str = _SAMPLE_PATH, byte_count: str = "3", sha256: str = _SAMPLE_DIGEST
) -> JsonObject:
    return {"path": path, "byte_count": byte_count, "sha256": sha256}


_MALFORMED_REFERENCE_CASES: tuple[tuple[JsonObject, str, str], ...] = (
    (
        {"prepared_build_roster": {"sha256": _SAMPLE_DIGEST}},
        "BENCH_SCHEMA_TYPE",
        "capability payload path must be a nonempty string",
    ),
    (
        {"observations": {"dtype_observations": [{"emitted_files": [{"sha256": _SAMPLE_DIGEST}]}]}},
        "BENCH_SCHEMA_TYPE",
        "capability payload path must be a nonempty string",
    ),
    (
        {
            "library_observations": [
                {"executed_program": {"emitted_files": [{"sha256": _SAMPLE_DIGEST}]}}
            ]
        },
        "BENCH_SCHEMA_TYPE",
        "capability payload path must be a nonempty string",
    ),
    (
        {"prepared_build_roster": "not-an-object"},
        "BENCH_SCHEMA_TYPE",
        "capability payload reference must be an object",
    ),
    (
        {"observations": []},
        "BENCH_SCHEMA_TYPE",
        "capability dtype_observations container must be an object",
    ),
    (
        {"observations": {"dtype_observations": {}}},
        "BENCH_SCHEMA_TYPE",
        "capability payload list must be an array",
    ),
    (
        {"prepared_build_roster": _ref(sha256="")},
        "BENCH_SCHEMA_TYPE",
        "capability payload sha256 must be a nonempty string",
    ),
    (
        {"prepared_build_roster": _ref(sha256="Z" * 64)},
        "BENCH_CAPABILITY_PAYLOAD",
        "invalid digest for capability payload sha256",
    ),
    (
        {"prepared_build_roster": _ref(path="../escape")},
        "BENCH_CAPABILITY_PAYLOAD",
        "capability payload path differs from sha256",
    ),
    (
        {"prepared_build_roster": _ref(byte_count="03")},
        "BENCH_CAPABILITY_PAYLOAD",
        "capability payload byte_count must be a canonical unsigned decimal string",
    ),
    (
        {"prepared_build_roster": _ref(byte_count=str(MAXIMUM_JSON_BYTES))},
        "BENCH_CAPABILITY_PAYLOAD",
        "capability payload directory is missing",
    ),
    (
        {"prepared_build_roster": _ref(byte_count=str(MAXIMUM_JSON_BYTES + 1))},
        "BENCH_CAPABILITY_PAYLOAD",
        "capability payload exceeds byte budget",
    ),
    (
        {"prepared_build_roster": _ref(byte_count="1" + "0" * 4999)},
        "BENCH_CAPABILITY_PAYLOAD",
        "capability payload exceeds byte budget",
    ),
    (
        {
            "prepared_build_roster": _ref(byte_count="3"),
            "observations": {"dtype_observations": [{"emitted_files": [_ref(byte_count="4")]}]},
        },
        "BENCH_CAPABILITY_PAYLOAD",
        "conflicting capability payload references",
    ),
    (
        {"extra_slot": _ref()},
        "BENCH_CAPABILITY_PAYLOAD",
        "undeclared capability payload reference",
    ),
    (
        {"extra_slot": {"path": "payloads"}},
        "BENCH_CAPABILITY_PAYLOAD",
        "undeclared capability payload reference",
    ),
    (
        {"observations": {"emitted_files": [_ref()]}},
        "BENCH_CAPABILITY_PAYLOAD",
        "undeclared capability payload reference",
    ),
)


@pytest.mark.parametrize(
    ("document", "expected_code", "expected_match"),
    _MALFORMED_REFERENCE_CASES,
    ids=(
        "pathless_prepared_build_roster",
        "pathless_dtype_emitted_file",
        "pathless_library_emitted_file",
        "non_object_reference",
        "non_object_container",
        "non_array_payload_list",
        "empty_sha256_string",
        "invalid_sha256_digest",
        "traversal_path_differs_from_sha256",
        "non_canonical_byte_count",
        "exact_budget_byte_count_admitted_past_parse",
        "declared_byte_count_exceeds_budget",
        "declared_byte_count_5000_digits_exceeds_budget",
        "conflicting_duplicate_digest_sizes",
        "undeclared_extra_key_payload_path",
        "undeclared_bare_payloads_path",
        "undeclared_one_level_off_emitted_files",
    ),
)
def test_should_refuse_pathless_malformed_or_conflicting_payload_references_when_parsed(
    tmp_path: Path, document: JsonObject, expected_code: str, expected_match: str
) -> None:
    # Given: a capability outputs directory without sidecars and one invalid payload entry.
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    evidence_path = outputs / "capability.json"

    # When: verifying the path-less, malformed, conflicting, or undeclared payload document.
    with pytest.raises(BenchmarkError, match=expected_match) as caught:
        verify_capability_payloads(evidence_path, document)

    # Then: verification refuses with the exact expected error code and refusal text.
    assert caught.value.code == expected_code
