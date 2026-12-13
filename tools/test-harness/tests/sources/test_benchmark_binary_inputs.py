"""Binary custody controls; synthetic files provide no engine measurement evidence."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import create_measurement_repository
from benchmark_registered_runtime_support import TEMPLATE, registered_repository
from benchmark_source_support import committed_synthetic_source_identity
from benchmark_support import run_git
from kamerton_benchmark.adaptive.adaptive_parameters import MAXIMUM_EVIDENCE_BYTES
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_inputs import (
    _captured_references,
    verify_route_inputs,
)
from kamerton_benchmark.models import _parse_cells, load_plan
from kamerton_benchmark.results.verify import _verify_inventory, verify_result_bundle
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime import retained_runtime_identity
from kamerton_benchmark.runtime.route_inputs import BINARY_REPLAY_SCOPE, verify_reference_identity
from kamerton_benchmark.storage.store import FileStore
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

registered_source_git = source_git_fixture


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("none", id="over-json-budget"),
        pytest.param("length", id="tampered-length"),
        pytest.param("byte", id="tampered-byte"),
    ],
)
def test_should_stream_binary_identity_when_artifact_exceeds_json_reader_budget(
    tmp_path: Path, mutation: str
) -> None:
    # Given: a synthetic binary one byte beyond the unchanged capped-reader budget.
    payload = b"\x00" * (MAXIMUM_JSON_BYTES + 1)
    binary = tmp_path / "runtime-image"
    binary.write_bytes(payload)
    reference: JsonObject = {
        "path": binary.name,
        "byte_count": len(payload),
        "sha256": sha256_bytes(payload),
        "role": "binary_identity",
    }
    with pytest.raises(BenchmarkError, match="file exceeds byte budget"):
        read_regular_file(binary)  # Parent red control: the original capped reader still refuses.
    if mutation == "length":
        reference["byte_count"] = len(payload) - 1
    elif mutation == "byte":
        with binary.open("r+b") as stream:
            stream.write(b"\x01")
    # When: the actual binary path/length/SHA guard uses the existing descriptor reader.
    if mutation == "none":
        verify_reference_identity(tmp_path, reference)
    else:
        with pytest.raises(BenchmarkError, match="byte count or digest differs"):
            verify_reference_identity(tmp_path, reference)
    # Then: no JSON budget is raised and no changed binary is admitted.
    assert MAXIMUM_JSON_BYTES == 16 * 1024 * 1024


def test_should_replay_captured_records_when_original_binary_payloads_are_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a build-only fake route, including large build and explicit runtime identities.
    fake = create_measurement_repository(tmp_path, kind="build")
    plan = load_json(fake.plan, "synthetic plan")
    cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
    declaration = require_object(cell["route_binding"], "route")
    payload = b"\x00" * (MAXIMUM_JSON_BYTES + 1)
    identities: list[JsonObject] = []
    for name in ("build/large-output", "build/runtime-image"):
        (fake.root / name).write_bytes(payload)
        identities.append(
            {"path": name, "byte_count": len(payload), "sha256": sha256_bytes(payload)}
        )
    require_array(declaration["build_outputs"], "outputs").append(identities[0])
    require_array(declaration["runtime_inputs"], "runtime").append(
        identities[1] | {"role": "binary_identity"}
    )
    fake.plan.write_bytes(canonical_json_bytes(plan))
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "synthetic binary identity inputs")
    monkeypatch.setattr(
        runtime_identity,
        "source_identity",
        committed_synthetic_source_identity,
    )
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    store = FileStore(fake.root / "build/benchmark")
    try:
        store.add_job(load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add")
        result = run_queued_job(fake.root, store)
        bundle = (
            fake.root
            / "build/benchmark"
            / str(require_array(result["result_bundles"], "bundles")[0])
        )
        raw = load_json(bundle / "raw.json", "captured raw")
        binding = require_object(raw["binding"], "binding")
        assert binding["binary_input_replay_scope"] == BINARY_REPLAY_SCOPE
        for reference in [*require_array(declaration["build_outputs"], "outputs"), identities[1]]:
            path = str(require_object(reference, "identity")["path"])
            assert not (bundle / "route-inputs" / path).exists()
            (fake.root / path).unlink()  # Only disposable synthetic fixture binaries are removed.
        # When: ordinary replay has only captured records, never a future installation.
        receipt = verify_result_bundle(bundle)
        changed = copy.deepcopy(binding)
        require_object(require_array(changed["build_outputs"], "outputs")[0], "output")[
            "sha256"
        ] = "f" * 64
        with pytest.raises(BenchmarkError, match="identities differ from plan"):
            verify_route_inputs(
                bundle,
                changed,
                _parse_cells(
                    plan["cells"],
                    inference=False,
                    parameters=require_object(plan["measurement_parameters"], "parameters"),
                )[0],
                measured=False,
            )
        # Then: replay says what it checked, while the same-plan identity splice is refused.
        assert receipt["binary_input_replay_scope"] == BINARY_REPLAY_SCOPE
        identity = require_object(
            load_json(bundle / "report.json", "report")["route_identity"], "route identity"
        )
        assert identity["binary_input_replay_scope"] == BINARY_REPLAY_SCOPE
        statuses = {
            str(require_object(value, "input")["path"]): require_object(value, "input")[
                "verification_status"
            ]
            for value in require_array(
                receipt["build_runtime_input_verification"], "input verification"
            )
        }
        assert statuses["build/large-output"] == statuses["build/runtime-image"] == "identity_bound"
        assert statuses["global.json"] == "rehashed"
    finally:
        store.close()


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("spec/engines.json", id="registry"),
        pytest.param("runtime.lock", id="dependency-lock"),
        pytest.param("workload", id="workload-source"),
        pytest.param("spec/python-package-layout.json", id="layout"),
    ],
)
def test_should_refuse_identity_only_role_when_replay_must_parse_the_record(
    tmp_path: Path, path: str
) -> None:
    # Given: an explicit wrong role on a registry or a bound runtime dependency lock.
    reference: JsonObject = {
        "path": path,
        "byte_count": 1,
        "sha256": "a" * 64,
        "role": "binary_identity",
    }
    binding: JsonObject = {
        "engine_id": "python_triton",
        "binary_input_replay_scope": BINARY_REPLAY_SCOPE,
        "layout": {"path": "spec/python-package-layout.json"},
        "training_profile": {"path": "workload", "byte_count": 1, "sha256": "b" * 64},
        "runtime_inputs": [reference],
        "build_outputs": [],
        "qualification_scenario_inputs": [],
        "qualification": None,
        "build_configuration": {
            "runtime_identity": {"dependency_locks": {"files": [{"path": "runtime.lock"}]}}
        },
    }
    # When: capture classifies the required contents by their semantic ownership.
    with pytest.raises(BenchmarkError, match="parsed replay input cannot be binary_identity"):
        _captured_references(tmp_path, binding)
    # Then: a caller cannot use the role to discard parsed authority or lock bytes.
    assert binding["runtime_inputs"] == [reference]


def test_should_refuse_binary_role_when_the_only_runtime_tuple_is_marked_for_omission(
    tmp_path: Path,
) -> None:
    # Given: a would-be tuple marked identity-only, so no authenticated parsed tuple exists.
    reference: JsonObject = {
        "path": "runtime-record",
        "byte_count": 1,
        "sha256": "a" * 64,
        "role": "binary_identity",
    }
    # When: the same designated tuple reader is used at admission and replay.
    with pytest.raises(BenchmarkError, match="exactly one retained runtime tuple"):
        retained_runtime_identity(tmp_path, [reference])
    # Then: no filesystem fallback or fabricated runtime identity is selected.
    assert not (tmp_path / "runtime-record").exists()


def test_should_refuse_binary_role_when_registered_launcher_source_is_needed_for_replay(
    tmp_path: Path,
    registered_source_git: None,
) -> None:
    # Given: the existing synthetic registered Julia authority and its source template.
    del registered_source_git
    query, cell, identity, _producer = registered_repository(tmp_path)
    binding = require_object(cell.route_binding, "route") | {
        "engine_id": cell.engine_id,
        "requested_execution": cell.requested_execution,
        "binary_input_replay_scope": BINARY_REPLAY_SCOPE,
        "layout": {"path": "spec/julia-package-layout.json"},
        "training_profile": cell.training_profile,
        "qualification_scenario_inputs": [],
        "build_configuration": {"runtime_identity": identity},
    }
    for value in require_array(binding["runtime_inputs"], "runtime"):
        reference = require_object(value, "reference")
        if reference["path"] == TEMPLATE:
            reference["role"] = "binary_identity"
    # When: capture resolves the template role from the real fixture layout owner.
    with pytest.raises(BenchmarkError, match="parsed replay input cannot be binary_identity"):
        _captured_references(query.root, binding)
    # Then: the bounded source script remains required, not an omitted executable payload.
    assert (query.root / TEMPLATE).is_file()


def test_should_keep_capture_bundle_cap_when_manifest_names_an_oversized_payload(
    tmp_path: Path,
) -> None:
    # Given: a synthetic manifest demanding more than the unchanged captured-byte budget.
    manifest: JsonObject = {
        "file_count": 1,
        "files": [
            {"path": "payload", "byte_count": MAXIMUM_EVIDENCE_BYTES + 1, "sha256": "a" * 64}
        ],
    }
    # When: ordinary inventory replay checks the declared capture budget before reading.
    with pytest.raises(BenchmarkError) as caught:
        _verify_inventory(tmp_path, manifest)
    # Then: binary identity support has not widened the bundle budget.
    assert caught.value.code == "BENCH_SCHEMA_TYPE"
    assert (
        str(caught.value)
        == f"artifact byte count must be an integer in [0, {MAXIMUM_EVIDENCE_BYTES}]"
    )
