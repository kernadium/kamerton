"""Test-only helpers for staging tiny ordinary training fixtures and diagnostic workloads."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from kamerton_benchmark.checksum_files import (
    ChecksumFileSpec,
    open_nofollow_directory,
    verify_checksum_file_at,
    write_checksum_file_at,
)
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_parameters import MAX_TRAIN_STEPS
from kamerton_benchmark.models import DIAGNOSTIC_WORKLOAD_SCHEMA, BenchmarkCell
from kamerton_benchmark.ordinary.ordinary_requests import (
    TINY_PARAMETER_SEED,
    artifact_reference,
    configuration,
    initialization_outputs,
    ordinary_request,
    output_declaration,
)
from kamerton_benchmark.ordinary.ordinary_train import INITIAL_ROLES, consume_completion
from kamerton_benchmark.storage.store import FileStore

PROTOCOL = "kamerton:engine_protocol:1.0"
TENSORPACK = "kamerton:tensorpack:1.0"
PROFILE = "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json"
_TINY_PROFILE_FIELDS = frozenset(
    {
        "schema",
        "source_literals",
        "model_configuration",
        "workload_configuration",
        "optimizer_configuration",
        "fixtures",
    }
)
_FIXTURE_DIRECTORY = "fixtures"
_FIXTURE_ROLES = ("input", "target")
_FIXTURE_FIELDS = frozenset({"byte_count", "path", "sha256"})
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
_FIXTURE_SPEC = ChecksumFileSpec(MAXIMUM_JSON_BYTES, "BENCH_PROFILE_DIGEST", "tiny fixture")
_TINY_STEP_COUNTS: JsonObject = {"W": 1, "R_warm": 1, "N": 1, "L": 2}


class TrainingWorker(Protocol):
    def execute(
        self, relative_work_directory: str, timeout_seconds: int, operation: str = "capabilities"
    ) -> JsonObject: ...


def tiny_profile_reference(root: Path) -> JsonObject:
    """Build a direct checksum reference to the committed tiny ordinary training profile."""
    payload = read_regular_file(root / PROFILE)
    return {"path": PROFILE, "byte_count": len(payload), "sha256": sha256_bytes(payload)}


def _bound_tiny_profile_sha256(cell: BenchmarkCell) -> str | None:
    reference = cell.training_profile
    if reference is None or reference.get("path") != PROFILE:
        return None
    digest = reference.get("sha256")
    return digest if isinstance(digest, str) else None


def prepare_training(
    root: Path, store: FileStore, bundle: Path, cell: BenchmarkCell, worker: TrainingWorker
) -> JsonObject:
    """Run one untimed init step against the verified tiny ordinary profile for test setups."""
    profile_path = root / PROFILE
    profile_bytes = read_regular_file(profile_path)
    profile = load_json(profile_path, "tiny ordinary profile")
    if _bound_tiny_profile_sha256(cell) != sha256_bytes(profile_bytes):
        raise BenchmarkError("BENCH_TRAIN_PROFILE", "queued profile binding differs")
    require_exact_fields(profile, _TINY_PROFILE_FIELDS, "tiny profile")
    fixtures = {role: tiny_fixture_bytes(profile_path, profile, role) for role in _FIXTURE_ROLES}
    store.create_once_json(bundle / "profile.json", profile)
    _retain_tiny_fixtures(store, bundle, fixtures)
    preparation = store.create_directory(
        bundle.relative_to(store.root) / "preparation/outputs"
    ).parent
    seed = canonical_json_bytes({"parameter_seed": TINY_PARAMETER_SEED})
    store.create_once_bytes(preparation / "seed.json", seed)
    request = ordinary_request(
        "init-" + sha256_bytes(profile_bytes),
        "init",
        cell.requested_execution,
        configuration(profile, cell.requested_execution, training=False),
        (
            [
                artifact_reference(
                    "initialization_input", "seed.json", seed, PROTOCOL, "application/json"
                )
            ],
            initialization_outputs(),
        ),
    )
    store.create_once_json(preparation / "request.json", request)
    response = worker.execute("preparation", cell.timeout_seconds, "init")
    store.create_once_json(
        preparation / "worker-response.json",
        {key: value for key, value in response.items() if key != "utilization"},
    )
    if response.get("status") == "cancelled":
        raise BenchmarkError("BENCH_CANCELLED", "ordinary init was cancelled")
    if response.get("exit_code") != 0:
        raise BenchmarkError(
            "BENCH_PREPARATION_EXIT",
            "ordinary init did not complete; retained report names its outcome",
        )
    consume_completion(preparation)
    return {
        "profile_sha256": sha256_bytes(canonical_json_bytes(profile)),
        "step_counts": dict(_TINY_STEP_COUNTS),
        "conformance_state": "no_evidence",
        "conformance_reason": "NET_QUAL_and_same_fixture_verdict_evidence_not_activated",
    }


def prepare_sample(
    store: FileStore, bundle: Path, sample: Path, cell: BenchmarkCell, position: tuple[str, str]
) -> int:
    """Stage one untimed tiny ordinary train request from a prepared init directory."""
    profile = load_json(bundle / "profile.json", "retained profile", canonical=True)
    initial = load_json(bundle / "preparation/outputs/report.json", "init report", canonical=True)
    inputs: list[JsonValue] = []
    outputs = {
        require_string(require_object(value, "init output")["name"], "name"): require_object(
            value, "init output"
        )
        for value in require_array(initial["outputs"], "outputs")
    }
    for name, initial_name in INITIAL_ROLES.items():
        original = outputs[initial_name]
        payload = read_regular_file(
            bundle / "preparation" / require_string(original["path"], "path")
        )
        store.create_once_bytes(sample / "inputs" / name, payload)
        inputs.append(
            artifact_reference(
                name,
                "inputs/" + name,
                payload,
                require_string(original["contract_id"], "contract"),
                require_string(original["media_type"], "media"),
            )
        )
    freeze = canonical_json_bytes({"frozen_cohort_ordinals": []})
    store.create_once_bytes(sample / "inputs/freeze_selection", freeze)
    inputs.append(
        artifact_reference(
            "freeze_selection", "inputs/freeze_selection", freeze, PROTOCOL, "application/json"
        )
    )
    request_id, arm = position
    count = 1 if arm == "A" else 2
    for ordinal in range(count):
        for role in _FIXTURE_ROLES:
            payload = tiny_fixture_bytes(bundle / "profile.json", profile, role)
            name = f"step_{ordinal:08d}_{role}"
            store.create_once_bytes(sample / "inputs" / name, payload)
            inputs.append(
                artifact_reference(
                    name,
                    "inputs/" + name,
                    payload,
                    TENSORPACK,
                    "application/vnd.kamerton.tensorpack.v1",
                )
            )
    request = ordinary_request(
        request_id,
        "train",
        cell.requested_execution,
        configuration(profile, cell.requested_execution, training=True),
        (
            inputs,
            [
                output_declaration("next_" + name)
                for name in INITIAL_ROLES
                if name != "initialization_record"
            ],
        ),
    )
    store.create_once_json(sample / "request.json", request)
    return count


def tiny_fixture_bytes(profile_path: Path, profile: JsonObject, role: str) -> bytes:
    """Read and verify one checksum-named binary tiny fixture via nofollow descriptors."""
    fixtures = require_object(profile.get("fixtures"), "fixtures")
    fixture = require_object(fixtures.get(role), "fixture")
    require_exact_fields(fixture, _FIXTURE_FIELDS, "tiny fixture")
    digest = require_sha256(
        fixture.get("sha256"), "tiny fixture sha256", error_code="BENCH_PROFILE_DIGEST"
    )
    byte_count = require_integer(
        fixture.get("byte_count"), 1, MAXIMUM_JSON_BYTES, "tiny fixture byte_count"
    )
    path = require_string(fixture.get("path"), "tiny fixture path")
    expected_name = f"{digest}.tpk"
    if path != f"{_FIXTURE_DIRECTORY}/{expected_name}":
        raise BenchmarkError("BENCH_PROFILE_DIGEST", "tiny fixture path differs from sha256")
    parent_fd = open_nofollow_directory(
        profile_path.parent, "BENCH_PROFILE_DIGEST", "tiny profile directory is unreadable"
    )
    try:
        try:
            fixtures_fd = os.open(_FIXTURE_DIRECTORY, _DIRECTORY_FLAGS, dir_fd=parent_fd)
        except OSError as error:
            raise BenchmarkError(
                "BENCH_PROFILE_DIGEST", "tiny fixture directory is unreadable"
            ) from error
        try:
            return verify_checksum_file_at(
                fixtures_fd, expected_name, byte_count, digest, _FIXTURE_SPEC
            )
        finally:
            os.close(fixtures_fd)
    finally:
        os.close(parent_fd)


def _retain_tiny_fixtures(store: FileStore, bundle: Path, fixtures: dict[str, bytes]) -> None:
    directory = store.create_directory(bundle.relative_to(store.root) / _FIXTURE_DIRECTORY)
    fixtures_fd = open_nofollow_directory(
        directory, "BENCH_PROFILE_DIGEST", "retained tiny fixture directory is unreadable"
    )
    try:
        for payload in fixtures.values():
            write_checksum_file_at(
                fixtures_fd,
                f"{sha256_bytes(payload)}.tpk",
                payload,
                _FIXTURE_SPEC,
                create_error_code="BENCH_STORE_WRITE",
            )
    finally:
        os.close(fixtures_fd)


def _workload_reference(root: Path, path: Path) -> JsonObject:
    payload = read_regular_file(path)
    return {
        "path": path.resolve(strict=True).relative_to(root.resolve(strict=True)).as_posix(),
        "byte_count": len(payload),
        "sha256": sha256_bytes(payload),
    }


def materialize_diagnostic_workload(
    root: Path, store: FileStore, relative_directory: Path, *, step_count: int
) -> JsonObject:
    """Deterministically materialize tiny inputs for single-route diagnostic workload tests."""
    count = require_integer(step_count, 20, MAX_TRAIN_STEPS, "diagnostic ordered step count")
    profile_path = root / PROFILE
    profile = load_json(profile_path, "tiny profile")
    require_exact_fields(profile, _TINY_PROFILE_FIELDS, "tiny profile")
    if profile.get("schema") != "kamerton.benchmark-tiny-input/v1":
        raise BenchmarkError("BENCH_TRAIN_PROFILE", "unknown tiny profile")
    fixtures = {role: tiny_fixture_bytes(profile_path, profile, role) for role in _FIXTURE_ROLES}
    if not store.root.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
        raise BenchmarkError("BENCH_ROUTE_INPUT", "workload store escapes the repository root")
    directory = store.create_directory(relative_directory)
    source = _workload_reference(root, root / PROFILE)
    descriptor: JsonObject = {
        "schema": DIAGNOSTIC_WORKLOAD_SCHEMA,
        "diagnostic_id": "existing-dotnet_educational-tiny-ordinary-train-inputs",
        "source_profile": source,
        "source_literals": profile["source_literals"],
        "ordered_step_count": count,
        "input_policy": "same tiny input/target pair at each ordered step",
        "qualification": None,
        "canonical_case": False,
        "accepted_baseline": False,
        "cross_engine_comparison": False,
        "scope": "single_route_only",
        "numerical_claim": "none; diagnostic descriptor, NOT an authenticated SCEN case manifest",
        "baseline_scope": "one route only; no accepted baseline or cross-engine comparison",
    }
    documents: dict[str, bytes] = {
        "seed.json": canonical_json_bytes({"parameter_seed": TINY_PARAMETER_SEED}),
        "freeze.json": canonical_json_bytes({"frozen_cohort_ordinals": []}),
        "diagnostic.json": canonical_json_bytes(descriptor),
        **{role + ".tpk": payload for role, payload in fixtures.items()},
    }
    for name, payload in documents.items():
        store.create_once_bytes(directory / name, payload)
    step: JsonObject = {
        role: _workload_reference(root, directory / (role + ".tpk")) for role in ("input", "target")
    }
    workload: JsonObject = {
        "schema": "kamerton.benchmark-workload/v1",
        **{
            name: profile[name]
            for name in ("model_configuration", "workload_configuration", "optimizer_configuration")
        },
        "initialization_input": _workload_reference(root, directory / "seed.json"),
        "freeze_selection": _workload_reference(root, directory / "freeze.json"),
        "scenario_manifest": _workload_reference(root, directory / "diagnostic.json"),
        "steps": [step.copy() for _ in range(count)],
    }
    store.create_once_json(directory / "workload.json", workload)
    return _workload_reference(root, directory / "workload.json")
