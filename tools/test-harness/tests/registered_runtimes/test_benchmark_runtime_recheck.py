"""Retained post-execution public-query custody, using only synthetic engine controls."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import create_measurement_repository
from benchmark_registered_runtime_support import TEMPLATE, registered_repository
from benchmark_source_support import committed_synthetic_source_identity
from benchmark_support import _git_executable
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_inputs import (
    retain_route_inputs,
    verify_route_inputs,
)
from kamerton_benchmark.measurement.measurement_routes import (
    prepare_measurement_route,
    reverify_measurement_route,
)
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.models import BenchmarkCell, _parse_cells, load_plan
from kamerton_benchmark.repeatability.assessment import MINIMUM_INDEPENDENT_EXECUTIONS
from kamerton_benchmark.results import execution
from kamerton_benchmark.results.execution import run_job
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.storage.artifacts import create_manifest, file_record
from kamerton_benchmark.storage.store import FileStore
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

registered_source_git = source_git_fixture


@pytest.fixture
def registered_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registered_source_git: None
) -> Path:
    """Complete synthetic public train custody, never Julia numerical/timing evidence."""
    del registered_source_git
    query, cell, _producer, _identity = registered_repository(tmp_path)
    declaration = require_object(cell.route_binding, "registered declaration")
    declaration["runtime_inputs"] = [
        row
        for row in require_array(declaration["runtime_inputs"], "runtime")
        if require_object(row, "input")["path"] != TEMPLATE
    ]
    document = load_json(query.root / "benchmarks/plans/fake.json", "synthetic plan")
    selected = require_object(require_array(document["cells"], "cells")[0], "cell")
    selected.update(
        engine_id=cell.engine_id,
        backend_id=cell.requested_execution["backend_id"],
        requested_execution=cell.requested_execution,
        route_binding=declaration,
    )
    document.update(cells=[selected], report_kind="correctness")
    params = require_object(document["measurement_parameters"], "parameters")
    params.pop("state_retention", None)
    path = query.root / "build/registered-plan.json"
    path.write_bytes(canonical_json_bytes(document))
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    store = FileStore(query.root / "build/benchmark")
    try:
        store.add_job(load_plan(query.root, path), expected_revision=0, client_request_id="add")
        result = run_queued_job(query.root, store)
        relative = require_array(result["result_bundles"], "bundles")[0]
        return query.root / "build/benchmark" / str(relative)
    finally:
        store.close()


def test_should_replay_complete_registered_bundle_when_launcher_template_is_derived(
    registered_bundle: Path,
) -> None:
    # Given: an explicit plan without the template, and the live owner's retained derived closure.
    raw = load_json(registered_bundle / "raw.json", "raw")
    binding = require_object(raw["binding"], "binding")
    plan = load_json(registered_bundle / "plan.json", "plan")
    declaration = require_object(
        require_object(require_array(plan["cells"], "cells")[0], "cell")["route_binding"],
        "declaration",
    )
    # When: the existing full bundle reader checks all init/train/public-query custody offline.
    receipt = verify_result_bundle(registered_bundle)
    # Then: only the exact registered template is appended, with no new qualification claim.
    inputs = require_array(binding["runtime_inputs"], "inputs")
    assert inputs[:-1] == declaration["runtime_inputs"]
    assert require_object(inputs[-1], "template")["path"] == TEMPLATE
    assert (
        receipt["sample_count"] == MINIMUM_INDEPENDENT_EXECUTIONS
        and receipt["engine_executed"] is False
    )
    samples = require_array(raw["correctness_samples"], "independent executions")
    assert (
        len({require_object(sample, "sample")["request_id"] for sample in samples})
        == MINIMUM_INDEPENDENT_EXECUTIONS
    )
    assert raw["qualification"] == "unqualified"


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("omitted", id="missing-derived-template"),
        pytest.param("extra", id="extra-undeclared-input"),
        pytest.param("tampered", id="changed-retained-template-bytes"),
    ],
)
def test_should_refuse_registered_input_replay_when_derived_template_closure_changes(
    registered_bundle: Path,
    fault: str,
) -> None:
    # Given: a complete synthetic registered bundle and its original explicit plan.
    raw = load_json(registered_bundle / "raw.json", "raw")
    binding = require_object(raw["binding"], "binding")
    plan = load_json(registered_bundle / "plan.json", "plan")
    cell = _parse_cells(
        plan["cells"],
        inference=False,
        parameters=require_object(plan["measurement_parameters"], "parameters"),
    )[0]
    inputs = require_array(binding["runtime_inputs"], "inputs")
    if fault == "omitted":
        inputs.pop()
    elif fault == "extra":
        inputs.append(dict(require_object(inputs[0], "input")))
    else:
        path = registered_bundle / "route-inputs" / TEMPLATE
        path.write_bytes(path.read_bytes() + b"\n")
    # When: the exact retained-plan closure checker runs, without consulting live installation.
    with pytest.raises(BenchmarkError) as caught:
        verify_route_inputs(registered_bundle, binding, cell, measured=False)
    # Then: omitted/extra identities and changed bytes remain refused, not a loose subset match.
    assert caught.value.code == "BENCH_ROUTE_INPUT"


def test_should_observe_real_source_when_setup_git_is_bound_under_empty_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a clean real fixture repository and the existing setup-resolved Git host.
    fake = create_measurement_repository(tmp_path)
    host = _git_executable()
    expected = runtime_identity.source_identity(
        fake.root, engine_id="dotnet_educational", git_executable=host
    )
    monkeypatch.setenv("PATH", "")
    # When: the real source query receives that explicit host without widening PATH.
    observed = runtime_identity.source_identity(
        fake.root, engine_id="dotnet_educational", git_executable=host
    )
    # Then: source identities remain real and unchanged despite the protected empty command path.
    assert observed == expected
    assert os.environ["PATH"] == ""


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("relative", id="relative-host"),
        pytest.param("symlink", id="unresolved-symlink-host"),
        pytest.param("parent-symlink", id="unresolved-parent-host"),
        pytest.param("nonexecutable", id="nonexecutable-host"),
    ],
)
def test_should_refuse_source_query_when_explicit_git_host_is_not_resolved_executable(
    tmp_path: Path, mutation: str
) -> None:
    # Given: one invalid explicit host instead of the existing resolved setup executable.
    host = tmp_path / "host"
    if mutation == "relative":
        host = Path("git")
    elif mutation == "symlink":
        host.symlink_to(_git_executable())
    elif mutation == "parent-symlink":
        actual = _git_executable()
        host.symlink_to(actual.parent, target_is_directory=True)
        host /= actual.name
    else:
        host.write_bytes(b"not executable")
        host.chmod(0o600)
    # When: host validation runs before either source command can execute.
    with pytest.raises(BenchmarkError, match="exact consumed source is unavailable") as caught:
        runtime_identity.source_identity(
            tmp_path, engine_id="dotnet_educational", git_executable=host
        )
    # Then: invalid paths preserve the existing explicit source refusal, never a fake identity.
    assert caught.value.code == "BENCH_ENGINE_SOURCE"
    assert caught.value.__cause__ is not None


@pytest.fixture
def rechecked_route(
    tmp_path: Path,
    registered_source_git: None,
) -> tuple[Path, Path, JsonObject, BenchmarkCell]:
    del registered_source_git
    query, cell, _producer, _identity = registered_repository(tmp_path)
    parent = query.root / "build/post-execution-control"
    store = FileStore(parent)
    owned_bundle = store.create_work_directory("synthetic-job", "synthetic-cell")
    bundle = parent / owned_bundle.relative_to(store.root)
    route = prepare_measurement_route(
        query.root, cell, owned_bundle / "build-logs", measured=True, storage_owner=store
    )
    try:
        retain_route_inputs(query.root, StorageContext(store, owned_bundle), route.binding)
        reverify_measurement_route(
            query.root,
            route.binding,
            log_directory=owned_bundle / "runtime-recheck",
            storage_owner=store,
        )
        return query.root, bundle, route.binding, cell
    finally:
        os.close(route.executable_fd)
        store.close()


def test_should_bind_every_recheck_output_when_cell_manifest_is_created(
    rechecked_route: tuple[Path, Path, JsonObject, BenchmarkCell],
) -> None:
    # Given: the same public producer observed before and after execution, entirely untimed.
    root, bundle, binding, cell = rechecked_route
    plan = replace(load_plan(root, Path("benchmarks/plans/fake.json")), cells=(cell,))
    expected: JsonObject = {
        "campaign_id": "synthetic-campaign",
        "job_id": "synthetic-job",
        "result_identity": "a" * 64,
        "state_directory_id": "synthetic-state",
    }
    # When: the existing route replay and manifest builder consume the post-execution closure.
    verify_route_inputs(bundle, binding, cell, measured=True)
    manifest = create_manifest(bundle, plan, cell, expected)
    inventory = {
        str(require_object(value, "file")["path"]): value
        for value in require_array(manifest["files"], "files")
    }
    # Then: every retained query request, response, output and independent fact has exact custody.
    paths = sorted(path for path in (bundle / "runtime-recheck").rglob("*") if path.is_file())
    assert paths
    assert all(
        inventory[path.relative_to(bundle).as_posix()] == file_record(bundle, path)
        for path in paths
    )
    assert "runtime-recheck/forward/outputs/report.json" in inventory
    assert "runtime-recheck/command.json" in inventory


@pytest.mark.parametrize(
    "fault,message",
    [
        pytest.param(
            "identity", "retained protocol runtime tuple changed", id="changed-runtime-tuple"
        ),
        pytest.param("command", "probe launch differs from timed route", id="changed-launch"),
    ],
)
def test_should_refuse_cell_replay_when_post_execution_public_query_is_tampered(
    rechecked_route: tuple[Path, Path, JsonObject, BenchmarkCell],
    fault: str,
    message: str,
) -> None:
    # Given: valid retained pre-execution and post-execution probes; only the latter is changed.
    _root, bundle, binding, cell = rechecked_route
    relative = "runtime-identity.json" if fault == "identity" else "command.json"
    path = bundle / "runtime-recheck" / relative
    document = load_json(path, "post-execution probe")
    if fault == "identity":
        document["source_tree"] = "e" * 40
    else:
        document["environment"] = {}
    path.write_bytes(canonical_json_bytes(document))
    # When: the ordinary cell replay checks its post-execution query, not just its initial probe.
    with pytest.raises(BenchmarkError, match=message) as failure:
        verify_route_inputs(bundle, binding, cell, measured=True)
    # Then: tampered recheck outputs never qualify an otherwise unchanged cell.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_refuse_live_recheck_when_public_loaded_image_identity_changes(
    rechecked_route: tuple[Path, Path, JsonObject, BenchmarkCell],
) -> None:
    # Given: an unchanged timed binding and a synthetic engine that now reports another image.
    root, bundle, binding, _cell = rechecked_route
    path = root / "build/synthetic-producer.json"
    producer = load_json(path, "synthetic live producer")
    files = require_array(require_object(producer["build_artifacts"], "images")["files"], "files")
    require_object(files[0], "image")["sha256"] = "e" * 64
    path.write_bytes(canonical_json_bytes(producer))
    # When: the post-execution recheck repeats the actual public protocol, not a mocked tuple.
    with pytest.raises(BenchmarkError, match="runtime tuple changed") as failure:
        reverify_measurement_route(root, binding, log_directory=bundle / "changed-live-probe")
    # Then: drift is refused while the failed public probe outputs remain retained.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"
    assert (bundle / "changed-live-probe/forward/outputs/report.json").is_file()


def test_should_keep_recheck_custody_internal_when_completed_cell_is_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a completed synthetic build-only cell and a fresh untimed recheck artifact.
    fake = create_measurement_repository(tmp_path, kind="build")
    expected_timeout = load_plan(fake.root, fake.plan).cells[0].timeout_seconds
    monkeypatch.setattr(
        runtime_identity,
        "source_identity",
        committed_synthetic_source_identity,
    )
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)

    def synthetic_recheck(
        _root: Path,
        _binding: object,
        *,
        log_directory: Path,
        storage_owner: FileStore | None = None,
        timeout_seconds: int = 90,
    ) -> None:
        assert storage_owner is store
        assert timeout_seconds == expected_timeout
        log_directory.mkdir(parents=True)
        (log_directory / "TEST_ONLY_RECHECK.txt").write_bytes(b"synthetic untimed recheck\n")

    monkeypatch.setattr(execution, "reverify_measurement_route", synthetic_recheck)
    store = FileStore(fake.root / "build/benchmark")
    try:
        store.add_job(load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add")
        run_queued_job(fake.root, store)
        job = next(iter(store.jobs()))
        job_id = str(job["job_id"])
        attempt_id = store.begin_attempt(
            job_id,
            expected_revision=int(str(store.load_queue()["revision"])),
            client_request_id="resume",
            retry_abandoned=False,
        )
        # When: resume returns the existing public run envelope, without expanding its schema.
        result = run_job(fake.root, store, job, attempt_id, retry_abandoned=False)
        envelope: JsonObject = {
            "schema": COMMAND_SCHEMA,
            "command": "run",
            "status": "success",
            "errors": [],
            "data": {
                "kind": "run",
                "dry_run": False,
                "orchestration_only": True,
                "publication_eligible": False,
                "measurement_claim": "none",
                "real_phase_cell_status": "ordinary_protocol_diagnostics_completed",
                "attempts": [result],
            },
        }
        validate_public_document(fake.root, "command-envelope.schema.json", envelope)
        # Then: exact custody survives in the internal terminal record, not the public result.
        terminal = load_json(store.attempts_path / f"{attempt_id}.json", "terminal", canonical=True)
        artifact = store.root / "runtime-rechecks" / attempt_id / "cell-one/TEST_ONLY_RECHECK.txt"
        assert terminal["runtime_rechecks"] == [file_record(store.root, artifact)]
        assert "runtime_rechecks" not in result
        assert result["completed_cell_ids"] == [] and result["skipped_cell_ids"] == ["cell-one"]
    finally:
        store.close()
