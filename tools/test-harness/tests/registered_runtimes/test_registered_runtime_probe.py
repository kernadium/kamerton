"""Specific public-probe refusals using a synthetic executable, never Julia evidence."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, call

import jsonschema
import pytest
from benchmark_registered_runtime_support import registered_repository, retained_binding
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_STRING_CHARACTERS,
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_work import PreparationContext, StorageContext
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.runtime import registered_runtime_probe, runtime_identity
from kamerton_benchmark.runtime.interpreted_runtime import query_runtime_identity
from kamerton_benchmark.runtime.registered_runtime_probe import verify_registered_probe
from kamerton_benchmark.runtime.runtime_identity import RuntimeQuery
from kamerton_benchmark.runtime.source_binding import source_projection
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from measurement.test_benchmark_measurement_build import located_source_git as source_git_fixture

registered_source_git = source_git_fixture


def test_should_read_reported_threads_when_capability_evidence_uses_sidecar_payload(
    tmp_path: Path,
) -> None:
    # Given: authenticated synthetic capability files with a detached >1 MiB roster sidecar.
    capabilities = tmp_path / "capabilities"
    outputs = capabilities / "outputs"
    payloads = outputs / "payloads"
    payloads.mkdir(parents=True)
    roster_bytes = b"r" * (MAXIMUM_JSON_STRING_CHARACTERS + 4)
    roster_digest = sha256_bytes(roster_bytes)
    (payloads / roster_digest).write_bytes(roster_bytes)
    (outputs / "report.json").write_bytes(
        canonical_json_bytes({"outputs": [{"path": "outputs/capability.json"}]})
    )
    (outputs / "capability.json").write_bytes(
        canonical_json_bytes(
            {
                "executed_runtime_identity": "TEST_ONLY mechanism=pinned_sgemm threads=32",
                "prepared_build_roster": {
                    "path": f"payloads/{roster_digest}",
                    "byte_count": str(len(roster_bytes)),
                    "sha256": roster_digest,
                },
            }
        )
    )
    execution: JsonObject = {
        "engine_id": "julia",
        "backend_id": "cpu_blas",
        "provider_id": "julia_project_owned_blas",
        "device_id": "cpu",
    }
    # When: the real post-probe BLAS projection reads capability.json, and then an oversized string.
    observed = registered_runtime_probe._reported_blas(tmp_path, execution)
    (outputs / "capability.json").write_bytes(
        canonical_json_bytes(
            {
                "executed_runtime_identity": "TEST_ONLY mechanism=pinned_sgemm threads=32",
                "oversized": "a" * (MAXIMUM_JSON_STRING_CHARACTERS + 1),
            }
        )
    )
    with pytest.raises(BenchmarkError, match="oversized string") as oversized_error:
        registered_runtime_probe._reported_blas(tmp_path, execution)
    # Then: detached sidecars succeed while inline strings above 1 MiB refuse.
    assert observed == {
        "mechanism": "pinned_sgemm",
        "threads": 32,
    }
    assert oversized_error.value.code == "BENCH_JSON_STRUCTURE"


@pytest.mark.parametrize(
    "completion_fails", [False, True], ids=["completion-passes", "completion-fails"]
)
def test_should_retain_untimed_forward_response_when_completion_is_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registered_source_git: None,
    completion_fails: bool,
) -> None:
    # Given: one shared forward probe with synthetic execution and publication boundaries.
    del registered_source_git
    query, cell, _producer, _identity = registered_repository(tmp_path)
    store = Mock(spec=FileStore)
    store.root = tmp_path
    storage = StorageContext(store, tmp_path)
    worker = Mock(spec=WorkerClient)
    events = Mock()
    preparation = Mock(return_value={"synthetic_profile": True})
    request = Mock()
    completion = Mock()
    if completion_fails:
        completion.side_effect = BenchmarkError("BENCH_TEST_FAILURE", "synthetic refusal")
    for name, operation in (
        ("prepare", preparation),
        ("request", request),
        ("execute", worker.execute),
        ("retain", store.create_once_json),
        ("completion", completion),
    ):
        events.attach_mock(operation, name)
    monkeypatch.setattr(registered_runtime_probe, "prepare_workload", preparation)
    monkeypatch.setattr(registered_runtime_probe, "prepare_probe_forward", request)
    monkeypatch.setattr(registered_runtime_probe, "require_successful_completion", completion)
    deadline = 123456789
    # When: either completion succeeds or its original failure propagates.
    if completion_fails:
        with pytest.raises(BenchmarkError, match="synthetic refusal"):
            registered_runtime_probe.execute_untimed_forward_probe(
                query, storage, cell, worker, deadline
            )
    else:
        registered_runtime_probe.execute_untimed_forward_probe(
            query, storage, cell, worker, deadline
        )
    # Then: preparation, request, untimed execution, retention and validation stay ordered.
    assert events.mock_calls == [
        call.prepare(
            query.root,
            storage,
            cell,
            PreparationContext(
                worker,
                {"workload_steps": 2, "inference_cycle_length": 1},
                deadline,
                forward_probe=True,
            ),
        ),
        call.request(
            query.root,
            storage,
            preparation.return_value,
            cell.requested_execution,
            engine_id=query.engine_id,
        ),
        call.execute(
            "forward", cell.timeout_seconds, "forward", measure=False, deadline_ns=deadline
        ),
        call.retain(tmp_path / "forward/worker-response.json", worker.execute.return_value),
        call.completion(worker.execute.return_value, work_dir=tmp_path / "forward"),
    ]


def test_should_refuse_snapshot_decoding_when_optional_canonical_package_is_absent() -> None:
    # Given: the ordinary minimal CLI package path, without the optional numerical decoder.
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    source = (
        "from pathlib import Path\n"
        "from kamerton_benchmark.runtime import registered_runtime_probe as probe\n"
        "from kamerton_benchmark.jsonio import BenchmarkError\n"
        "try:\n"
        "    probe._snapshot_producer(Path('.'), {}, {})\n"
        "except BenchmarkError as error:\n"
        "    print(error.code, str(error))\n"
    )
    # When: that minimal process actually requests snapshot decoding, rather than CLI arguments.
    completed = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        check=False,
        env=environment,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    # Then: it refuses explicitly instead of skipping or duplicating canonical validation.
    assert completed.returncode == 0 and completed.stderr == b""
    assert completed.stdout == b"BENCH_RUNTIME_IDENTITY canonical snapshot decoder is unavailable\n"


def test_should_propagate_import_failure_when_present_canonical_package_has_broken_dependency(
    tmp_path: Path,
) -> None:
    # Given: a synthetic present canonical package whose own import has an unrelated failure.
    package = tmp_path / "kamerton_canonical"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import TEST_ONLY_MISSING_CANONICAL_DEPENDENCY\n", encoding="utf-8"
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(tmp_path), str(Path(__file__).resolve().parents[2] / "src"))
    )
    # When: the module's ordinary top-level import reaches that broken, present package.
    completed = subprocess.run(
        [sys.executable, "-c", "from kamerton_benchmark.runtime import registered_runtime_probe"],
        capture_output=True,
        check=False,
        env=environment,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    # Then: only a specifically absent canonical package is optional; other failures propagate.
    assert completed.returncode == 1 and completed.stdout == b""
    assert b"ModuleNotFoundError: No module named 'TEST_ONLY_MISSING_CANONICAL_DEPENDENCY'" in (
        completed.stderr
    )


@pytest.fixture
def public_probe(
    tmp_path: Path,
    registered_source_git: None,
) -> tuple[RuntimeQuery, BenchmarkCell, JsonObject, Path]:
    del registered_source_git
    query, cell, _producer, _identity = registered_repository(tmp_path)
    directory = query.root / "build/probe-control"
    identity = query_runtime_identity(replace(query, log_directory=directory))
    return query, cell, identity, directory


@pytest.mark.parametrize(
    "fault,message",
    [
        pytest.param("phase", "probe snapshot belongs to another phase or route", id="wrong-phase"),
        pytest.param("route", "probe snapshot belongs to another phase or route", id="wrong-route"),
        pytest.param("digest", "public forward snapshot is malformed", id="malformed-digest"),
        pytest.param(
            "unknown", "public forward snapshot is malformed", id="unknown-snapshot-field"
        ),
        pytest.param(
            "missing", "public forward snapshot is malformed", id="missing-snapshot-field"
        ),
    ],
)
def test_should_refuse_public_snapshot_when_count_route_or_canonical_shape_differs(
    public_probe: tuple[RuntimeQuery, BenchmarkCell, JsonObject, Path],
    fault: str,
    message: str,
) -> None:
    # Given: authenticated synthetic forward artifacts with one changed snapshot fact.
    query, cell, identity, directory = public_probe
    path = directory / "forward/outputs/report.json"
    report = load_json(path, "synthetic report")
    provenance = require_object(report["provenance"], "provenance")
    snapshots = require_array(provenance["snapshots"], "snapshots")
    snapshot = require_object(snapshots[0], "snapshot")
    if fault == "phase":
        require_object(snapshot["snapshot_identity"], "identity")["phase"] = "backward"
    elif fault == "route":
        executions = require_object(snapshot["execution_identities"], "executions")
        require_object(executions["resolved_execution"], "resolved")["device_id"] = "other"
    elif fault == "digest":
        snapshot["parameter_generation_id"] = "invalid"
    elif fault == "unknown":
        snapshot["invented"] = True
    else:
        del snapshot["parameter_generation_id"]
    path.write_bytes(canonical_json_bytes(report))
    # When: replay consumes the real fixture output and the canonical snapshot validator.
    with pytest.raises(BenchmarkError, match=message) as failure:
        verify_registered_probe(
            directory,
            retained_binding(query, cell, identity),
            identity,
            authenticate_live_files=False,
        )
    # Then: this particular snapshot refusal fires, not a different generic binding error.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


@pytest.mark.parametrize(
    "count,validator",
    [
        pytest.param(0, "minItems", id="absent-snapshot"),
        pytest.param(2, "maxItems", id="multiple-snapshots"),
    ],
)
def test_should_refuse_public_completion_when_forward_snapshot_count_is_not_one(
    public_probe: tuple[RuntimeQuery, BenchmarkCell, JsonObject, Path],
    count: int,
    validator: str,
) -> None:
    # Given: a complete synthetic public forward report with an invalid snapshot count.
    query, cell, identity, directory = public_probe
    path = directory / "forward/outputs/report.json"
    report = load_json(path, "synthetic report")
    provenance = require_object(report["provenance"], "provenance")
    snapshot = require_array(provenance["snapshots"], "snapshots")[0]
    provenance["snapshots"] = [copy.deepcopy(snapshot) for _ in range(count)]
    path.write_bytes(canonical_json_bytes(report))
    # When: the existing ordinary forward schema admits the consumed public completion.
    with pytest.raises(BenchmarkError, match="generic ordinary wire document differs") as failure:
        verify_registered_probe(
            directory,
            retained_binding(query, cell, identity),
            identity,
            authenticate_live_files=False,
        )
    # Then: the exact schema count refusal, not another wire or binding failure, is observed.
    assert failure.value.code == "BENCH_PUBLIC_SCHEMA"
    cause = failure.value.__cause__
    assert isinstance(cause, jsonschema.ValidationError)
    assert len(cause.context) == 1
    assert cause.context[0].validator == validator
    assert list(cause.context[0].absolute_path) == ["provenance", "snapshots"]


@pytest.mark.parametrize(
    "fault,message",
    [
        pytest.param("source", "probe source differs from bound checkout", id="changed-source"),
        pytest.param("command", "probe launch differs from timed route", id="changed-command"),
        pytest.param(
            "identity", "retained protocol runtime tuple changed", id="changed-runtime-tuple"
        ),
    ],
)
def test_should_refuse_public_replay_when_retained_independent_binding_changes(
    public_probe: tuple[RuntimeQuery, BenchmarkCell, JsonObject, Path],
    fault: str,
    message: str,
) -> None:
    # Given: one complete probe with one changed retained independent fact.
    query, cell, identity, directory = public_probe
    relative, field = {
        "source": ("source.json", "source_tree"),
        "command": ("command.json", "environment"),
        "identity": ("runtime-identity.json", "source_tree"),
    }[fault]
    path = directory / relative
    document = load_json(path, "synthetic probe fact")
    document[field] = {} if fault == "command" else "e" * 40
    path.write_bytes(canonical_json_bytes(document))
    # When: replay joins the retained probe to its unchanged timed-route declaration.
    with pytest.raises(BenchmarkError, match=message) as failure:
        verify_registered_probe(
            directory,
            retained_binding(query, cell, identity),
            identity,
            authenticate_live_files=False,
        )
    # Then: the specific independent join refuses before any comparison claim.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_refuse_probe_when_clean_source_changes_during_public_calls(
    tmp_path: Path,
    registered_source_git: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del registered_source_git
    # Given: the first observed Git identity and a different identity after public calls.
    query, _cell, _producer, identity = registered_repository(tmp_path)
    source = source_projection(identity)
    observations = iter((source, source | {"source_tree": "e" * 40}))

    def observed_source(_root: Path, *, engine_id: str) -> JsonObject:
        assert engine_id == "julia"
        return next(observations)

    monkeypatch.setattr(runtime_identity, "source_identity", observed_source)
    # When: init, forward and capabilities finish but the independent source recheck differs.
    with pytest.raises(
        BenchmarkError, match="source changed during public producer probe"
    ) as failure:
        registered_runtime_probe.query_registered_runtime(
            replace(query, log_directory=query.root / "build/source-drift-control")
        )
    # Then: an engine's unchanged source echo cannot qualify a changed checkout.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


def test_should_replay_probe_when_public_receipts_and_independent_binding_are_unchanged(
    public_probe: tuple[RuntimeQuery, BenchmarkCell, JsonObject, Path],
) -> None:
    # Given: retained public init, forward and capabilities from the same synthetic launcher.
    query, cell, identity, directory = public_probe
    # When: the entire public closure is replayed without engine execution.
    verify_registered_probe(
        directory,
        retained_binding(query, cell, identity),
        identity,
        authenticate_live_files=False,
    )
    # Then: all three protocol operations were untimed and the runtime tuple was retained.
    assert load_json(directory / "runtime-identity.json", "runtime") == identity
    assert all(
        load_json(directory / operation / "worker-response.json", "response")["duration_ns"] is None
        for operation in ("preparation", "forward", "capabilities")
    )


@pytest.mark.parametrize(
    "inherited",
    [
        pytest.param(None, id="no-inherited-variable"),
        pytest.param("1", id="inherited-single-thread-pin"),
    ],
)
@pytest.mark.parametrize(
    "kernel_set", [None, "Cooperlake", "unreported"], ids=["none", "cooperlake", "unreported"]
)
def test_should_record_the_engine_reported_blas_threads_when_the_eager_cpu_route_is_probed(
    tmp_path: Path,
    registered_source_git: None,
    inherited: str | None,
    kernel_set: str | None,
) -> None:
    del registered_source_git
    # Given: the eager CPU launcher sets its own BLAS threads, whatever the caller exported.
    query, _cell, _producer, _identity = registered_repository(tmp_path)
    environment = query.environment | {
        "FAKE_EXECUTED_RUNTIME": "julia 1.13.1 TEST_ONLY_cpu "
        "mechanism=pinned_sbgemm_ftz_daz_permitted threads=32"
        + ("" if kernel_set is None else " blas_kernel_set=" + kernel_set)
    }
    environment.pop("OPENBLAS_NUM_THREADS", None)
    if inherited is not None:
        environment["OPENBLAS_NUM_THREADS"] = inherited
    directory = query.root / "build/blas-report-control"
    # When: the public probe runs init, forward and capabilities through that launcher.
    query_runtime_identity(replace(query, environment=environment, log_directory=directory))
    # Then: the probe records the engine's own count, never the inherited variable.
    assert load_json(directory / "blas-setting.json", "recorded BLAS setting") == {
        "mechanism": "pinned_sbgemm_ftz_daz_permitted",
        "threads": 32,
    }


@pytest.mark.parametrize(
    "executed",
    [
        pytest.param("julia 1.13.1 TEST_ONLY_cpu mechanism=pinned_sgemm", id="missing-threads"),
        pytest.param(
            "julia 1.13.1 TEST_ONLY_cpu mechanism=pinned_sgemm threads=all",
            id="non-integer-threads",
        ),
        pytest.param(
            "julia 1.13.1 TEST_ONLY_cpu mechanism=pinned_sgemm threads=0", id="zero-threads"
        ),
        pytest.param(
            "julia 1.13.1 TEST_ONLY_cpu mechanism=pinned_sgemm threads=04", id="padded-threads"
        ),
        pytest.param("julia 1.13.1 TEST_ONLY_cpu threads=4", id="missing-mechanism"),
        pytest.param(
            "julia test mechanism=pinned_sgemm threads=4 blas_kernel_set=", id="empty-kernel"
        ),
        pytest.param(
            "julia test mechanism=pinned_sgemm threads=4 blas_kernel_set=Cooper lake",
            id="split-kernel",
        ),
        pytest.param(
            "julia test mechanism=pinned_sgemm threads=4 blas_kernel_set=Cooperlake extra=x",
            id="unknown-suffix",
        ),
        pytest.param(
            "julia test mechanism=old mechanism=pinned_sgemm threads=4", id="duplicate-mechanism"
        ),
        pytest.param(
            "julia test threads=2 mechanism=pinned_sgemm threads=4", id="duplicate-threads"
        ),
        pytest.param(
            "julia test mechanism=pinned_sgemm threads=4 "
            "blas_kernel_set=Zen blas_kernel_set=Cooperlake",
            id="duplicate-kernel",
        ),
        pytest.param(
            "julia test blas_kernel_set=Zen mechanism=pinned_sgemm threads=4", id="misplaced-kernel"
        ),
    ],
)
def test_should_refuse_the_probe_when_the_eager_cpu_engine_does_not_report_its_blas_threads(
    tmp_path: Path, registered_source_git: None, executed: str
) -> None:
    del registered_source_git
    # Given: an eager CPU engine whose capability evidence states no well-formed BLAS setting.
    query, _cell, _producer, _identity = registered_repository(tmp_path)
    query = replace(
        query,
        environment=query.environment | {"FAKE_EXECUTED_RUNTIME": executed},
        log_directory=query.root / "build/blas-report-refusal",
    )
    # When: the public probe records the engine's own BLAS setting.
    with pytest.raises(BenchmarkError, match="does not report its BLAS threads") as failure:
        registered_runtime_probe.query_registered_runtime(query)
    # Then: no probe is retained with an inherited or invented thread count.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"


@pytest.mark.parametrize(
    "recorded",
    [
        pytest.param({"mechanism": "pinned_sgemm", "threads": 5}, id="changed-thread-count"),
        pytest.param(None, id="missing-record"),
    ],
)
def test_should_refuse_replay_when_the_recorded_blas_setting_differs_from_the_engine_report(
    public_probe: tuple[RuntimeQuery, BenchmarkCell, JsonObject, Path],
    recorded: JsonObject | None,
) -> None:
    # Given: a complete probe whose BLAS record differs from the engine's retained report.
    query, cell, identity, directory = public_probe
    record = directory / "blas-setting.json"
    if recorded is None:
        record.unlink()
    else:
        record.write_bytes(canonical_json_bytes(recorded))
    # When: replay rereads the engine's own report from the retained capability evidence.
    with pytest.raises(BenchmarkError, match="recorded BLAS setting differs") as failure:
        verify_registered_probe(
            directory,
            retained_binding(query, cell, identity),
            identity,
            authenticate_live_files=False,
        )
    # Then: the recorded thread count cannot drift from what the engine ran.
    assert failure.value.code == "BENCH_RUNTIME_IDENTITY"
