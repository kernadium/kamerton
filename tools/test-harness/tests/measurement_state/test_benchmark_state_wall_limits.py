"""Integrated synthetic wall-limit custody, including >16 MiB states; not numerical evidence."""

from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job
from benchmark_measurement_support import healthy_boundary, reference
from benchmark_support import FakeRepository, run_git
from kamerton_benchmark.adaptive.adaptive_collection import AdaptiveLimitError
from kamerton_benchmark.jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_samples
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_state_records import (
    record_point,
    run_recorded_sample,
)
from kamerton_benchmark.measurement.measurement_state_replay import verify_sample_record
from kamerton_benchmark.measurement.measurement_work import (
    PreparationContext,
    SampleInvocation,
    SampleWork,
    StorageContext,
    prepare_measurement_sample,
    prepare_workload,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.results.report import derived_sample_id
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.process_supervision import CLEAN_DESCENDANTS_STATUS
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_benchmark.train_session.collection import TrainSessionCollector
from kamerton_benchmark.train_session.session import run_train_session_sample

from measurement_state.state_records_support import bind_records_runtime, records_repository

_EXPECTED_TRANSIENT_LARGE_FILES = 4
_MINIMUM_REPEATED_SAMPLES = 2


def rewrite_synthetic_engine(fake: FakeRepository, old: str, replacement: str) -> None:
    plan = load_json(fake.plan, "synthetic plan")
    cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
    route = require_object(cell["route_binding"], "route")
    executable = Path(str(require_array(route["argv"], "argv")[0]))
    source = executable.read_text(encoding="utf-8")
    assert source.count(old) == 1
    executable.write_text(source.replace(old, replacement), encoding="utf-8")
    for value in require_array(route["build_outputs"], "outputs"):
        row = require_object(value, "output")
        if fake.root / str(row["path"]) == executable:
            row.update(reference(fake.root, str(row["path"])))
    fake.plan.write_bytes(canonical_json_bytes(plan))
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "TEST_ONLY synthetic engine mutation")


def enlarge_synthetic_states(fake: FakeRepository) -> None:
    init_old = '        payload = encode({"TEST_ONLY_FAKE": declaration["name"]})'
    init_new = (
        init_old
        + '\n        if declaration["media_type"] == "application/vnd.kamerton.tensorpack.v1":'
        + f'\n            payload += b"x" * {MAXIMUM_JSON_BYTES + 1}'
    )
    rewrite_synthetic_engine(fake, init_old, init_new)
    session_old = (
        '                    data = f"cyclic-{decl[\'name\']}-{completed}".encode("ascii")'
    )
    session_new = (
        session_old
        + '\n                    if decl["media_type"] == "application/vnd.kamerton.tensorpack.v1":'
        + f'\n                        data += b"x" * {MAXIMUM_JSON_BYTES + 1}'
    )
    rewrite_synthetic_engine(fake, session_old, session_new)


def run_records_job(fake: FakeRepository) -> Path:
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add")
        result = run_queued_job(fake.root, store)
        return (store.root / str(require_array(result["result_bundles"], "bundles")[0])).resolve()


def test_should_publish_limit_outcome_when_large_initial_leases_exhaust_evidence_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: >16 MiB fake TensorPacks and no retained-evidence room before calibration launch.
    fake = records_repository(tmp_path)
    enlarge_synthetic_states(fake)
    bind_records_runtime(monkeypatch)
    monkeypatch.setattr(TrainSessionCollector, "_room_for_session", lambda _self, _later: False)
    # When: calibration sees retained_evidence exhausted before launching any session.
    bundle = run_records_job(fake)
    raw = load_json(bundle / "raw.json", "raw")
    metadata = require_object(raw["train_session"], "train_session")
    initial = load_json(bundle / "preparation/outputs/report.json", "initial")
    # Then: streaming, durable limit outcome, final disposal and hardware-free replay join cleanly.
    assert metadata["outcome"] == "unmeasurable_within_plan_limits"
    assert metadata["limit_reason"] == "retained_evidence"
    assert metadata["calibration"] is None and metadata["intervals"] == []
    assert any(
        int(str(require_object(value, "initial")["byte_count"])) > MAXIMUM_JSON_BYTES
        for value in require_array(initial["outputs"], "outputs")
    )
    assert [path.name for path in (bundle / "preparation/outputs").iterdir()] == ["report.json"]
    assert verify_result_bundle(bundle)["engine_executed"] is False


@pytest.mark.parametrize(
    "attack",
    [
        pytest.param("outputs", id="symlinked-output-directory"),
        pytest.param("request", id="rewritten-request-outside-prefix"),
    ],
)
def test_should_retain_failed_scratch_when_engine_redirects_declared_state_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attack: str
) -> None:
    # Given: an actual supervised fake cyclic engine, with unrelated outside bytes and inodes.
    fake = records_repository(tmp_path)
    outside = tmp_path / "TEST_ONLY-outside"
    outside.mkdir()
    for name in (
        "victim",
        "report.json",
        "next_parameters",
        "next_optimizer_state_tensorpack",
        "next_optimizer_state",
        "next_neuron_reset_ledger",
    ):
        (outside / name).write_bytes(b"TEST_ONLY outside bytes")
    before = {path.name: (path.read_bytes(), path.stat()) for path in outside.iterdir()}
    old = '                Path("outputs/report.json").write_bytes(payload)'
    mutation = (
        '                Path("outputs").rename("TEST_ONLY-original-outputs")\n'
        f'                Path("outputs").symlink_to({str(outside)!r}, target_is_directory=True)'
        if attack == "outputs"
        else (
            f'                Path("elsewhere").symlink_to({str(outside)!r}, '
            "target_is_directory=True)\n"
            '                req["expected_outputs"][0]["path"] = "elsewhere/victim"\n'
            '                Path("request.json").write_bytes(encode(req))'
        )
    )
    rewrite_synthetic_engine(fake, old, old + "\n" + mutation)
    bind_records_runtime(monkeypatch)
    # When: the ordinary engine cleanly exits after redirecting a declaration or directory.
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add")
        with pytest.raises(BenchmarkError) as caught:
            run_queued_job(fake.root, store)
        paths = [path.resolve() for path in store.root.rglob("state-record.json")]
    # Then: an explicit failed record is durable, all leases remain, and outside is untouched.
    assert caught.value.code in {
        "BENCH_JSON_INVALID",
        "BENCH_SESSION_REPLAY",
        "BENCH_FILE_READ",
        "BENCH_STATE_RECORD",
        "BENCH_STATE_ROOT",
        "BENCH_TRAIN_ARTIFACT",
        "BENCH_SESSION_PROTOCOL",
    }
    assert len(paths) == 1
    sample = paths[0].parent
    record = load_json(paths[0], "record")
    assert record["status"] == "failed" and record["cleanup"] == "retained_for_recovery"
    errors = [
        require_object(value, "error")
        for value in require_array(record["fingerprint_errors"], "errors")
    ]
    assert errors
    if attack == "request":
        assert any(
            error["code"] in {"BENCH_JSON_CANONICAL", "BENCH_TRAIN_ARTIFACT"} for error in errors
        )
    else:
        assert all(error["code"] == "BENCH_STATE_ROOT" for error in errors)
    assert list((sample / "inputs").iterdir()) and not (sample / "state-disposition.json").exists()
    assert {path.name for path in outside.iterdir()} == set(before)
    for path in outside.iterdir():
        payload, metadata = before[path.name]
        assert path.stat() == metadata and path.read_bytes() == payload


def test_should_record_binding_failure_when_request_is_substituted_after_a_joined_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: real supervised fake training; substitution is injected at the returned-response seam.
    fake = records_repository(tmp_path)
    bind_records_runtime(monkeypatch)
    monkeypatch.setenv("FAKE_BENCH_LOG", os.fspath(fake.log))
    outside = tmp_path / "TEST_ONLY-outside"
    outside.mkdir()
    victim = outside / "victim"
    victim.write_bytes(b"outside bytes")
    before = victim.stat()
    original = run_train_session_sample

    def substitute(
        context: MeasurementContext,
        relative: Path,
        directory: Path,
        *,
        measure: bool,
    ) -> JsonObject:
        response = original(context, relative, directory, measure=measure)
        request = load_json(directory / "request.json", "request")
        require_object(require_array(request["expected_outputs"], "outputs")[0], "output")[
            "path"
        ] = str(victim)
        (directory / "request.json").write_bytes(canonical_json_bytes(request))
        return response

    monkeypatch.setattr(measurement_samples, "run_train_session_sample", substitute)
    # When: the controller receives actual joined completion but sees changed engine-writable JSON.
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add")
        with pytest.raises(BenchmarkError, match="declared artifact fingerprint failed") as caught:
            run_queued_job(fake.root, store)
        path = next(store.root.rglob("state-record.json")).resolve()
    # Then: its independent pre-launch digest refuses all declarations and retains every state.
    assert caught.value.code == "BENCH_STATE_RECORD"
    record = load_json(path, "record")
    errors = require_array(record["fingerprint_errors"], "errors")
    assert (
        len(errors) == 1
        and require_object(errors[0], "error")["message"] == "harness-written request changed"
    )
    assert record["launch_status"] == "terminal_response" and record["status"] == "failed"
    assert record["cleanup"] == "retained_for_recovery" and record["transient_files"] == []
    assert (
        list((path.parent / "inputs").iterdir())
        and not (path.parent / "state-disposition.json").exists()
    )
    assert victim.stat() == before and victim.read_bytes() == b"outside bytes"


def test_should_finish_repeated_training_when_large_synthetic_states_use_bounded_scratch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: >16 MiB synthetic TensorPacks in ordinary init and every repeated training output.
    fake = records_repository(tmp_path)
    enlarge_synthetic_states(fake)
    bind_records_runtime(monkeypatch)
    write = FileStore.create_once_json
    observed: list[int] = []

    def persist(store: FileStore, path: Path, value: JsonValue, *, document_kind: str = "") -> None:
        if path.name == "state-record.json":
            record = require_object(value, "record")
            assert record["status"] == "succeeded"
            assert [entry.name for entry in Path(str(record["initial_source"])).iterdir()] == [
                "report.json"
            ]
            transient = [
                require_object(row, "file")
                for row in require_array(record["transient_files"], "transient")
            ]
            large = [row for row in transient if int(str(row["byte_count"])) > MAXIMUM_JSON_BYTES]
            assert len(large) == _EXPECTED_TRANSIENT_LARGE_FILES, (
                "two leased initial and two current output TensorPacks"
            )
            observed.append(sum(int(str(row["byte_count"])) for row in large))
        write(store, path, value, document_kind=document_kind)

    monkeypatch.setattr(FileStore, "create_once_json", persist)
    # When: the actual supervised fake init/train, final drain, record and cleanup paths repeat.
    bundle = run_records_job(fake)
    raw = load_json(bundle / "raw.json", "raw")
    # Then: each sample owns only initial/current states and replay uses records, not raw states.
    assert require_object(raw["train_session"], "train_session")["scored_set_started"] is True
    assert len(observed) > _MINIMUM_REPEATED_SAMPLES and max(observed) < 5 * MAXIMUM_JSON_BYTES
    assert all(
        not list((sample / "inputs").iterdir())
        and [path.name for path in (sample / "outputs").iterdir()] == ["report.json"]
        for sample in (bundle / "samples").iterdir()
    )
    assert verify_result_bundle(bundle)["engine_executed"] is False


def test_should_leave_scratch_when_terminal_create_once_write_is_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a successful synthetic invocation and an injected terminal-record persistence failure.
    fake = records_repository(tmp_path)
    bind_records_runtime(monkeypatch)
    monkeypatch.setenv("FAKE_BENCH_LOG", os.fspath(fake.log))
    original = FileStore.create_once_json

    def write(
        store: FileStore, path: Path, document: JsonValue, *, document_kind: str = ""
    ) -> None:
        if path.name == "state-record.json":
            raise OSError("TEST_ONLY interrupted durable record write")
        original(store, path, document, document_kind=document_kind)

    monkeypatch.setattr(FileStore, "create_once_json", write)
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(load_plan(fake.root, fake.plan), expected_revision=0, client_request_id="add")
        # When: persistence fails before any transient-state removal.
        with pytest.raises(BenchmarkError, match="interrupted durable record write"):
            run_queued_job(fake.root, store)
        notes = [path.resolve() for path in store.root.rglob("state-recovery.json")]
    # Then: the recovery note identifies both scratch locations and none of its states are deleted.
    assert len(notes) == 1 and not (notes[0].parent / "state-record.json").exists()
    note = load_json(notes[0], "recovery")
    assert note["status"] == "started" and note["scratch_location"] == str(notes[0].parent)
    assert Path(str(note["initial_source"])).is_dir()
    assert list((notes[0].parent / "inputs").iterdir())
    assert list((notes[0].parent / "outputs").iterdir())


def _write_malformed_interruption(
    context: MeasurementContext,
    sample: Path,
    sample_id: str,
    request_binding: dict[str, str],
) -> JsonObject:
    context.store.create_directory(
        context.bundle.relative_to(context.store.root) / "samples" / sample_id / "outputs"
    )
    req = prepare_measurement_sample(
        context.root,
        StorageContext(store=context.store, directory=context.bundle),
        SampleWork(
            profile=context.profile, cell=context.cell, records_only=True, train_session=True
        ),
        SampleInvocation(directory=sample, step_count=2, request_id="req-wall"),
    )
    request_binding["sha256"] = sha256_bytes(canonical_json_bytes(req))
    (sample / "outputs/report.json").write_bytes(b"TEST_ONLY malformed")
    context.store.create_once_json(
        sample / "worker-response.json",
        {
            "status": "timed_out",
            "descendant_cleanup_status": CLEAN_DESCENDANTS_STATUS,
            "duration_ns": None,
            "timing_scope": "untimed_functional_protocol_smoke",
        },
    )
    raise AdaptiveLimitError("wall_time_seconds")


def _prepare_wall_context(
    fake: FakeRepository, store: FileStore, worker: WorkerClient, bundle: Path
) -> tuple[MeasurementContext, JsonObject]:
    plan = load_plan(fake.root, fake.plan)
    cell = plan.cells[0]
    parameters = require_object(plan.measurement_parameters, "parameters")
    worker.enable_measurement_state_records()
    worker.disable_utilization_for_qualification()
    profile = prepare_workload(
        fake.root,
        StorageContext(store=store, directory=bundle),
        cell,
        PreparationContext(worker=worker, parameters=parameters),
    )
    scope: JsonObject = {
        "job_id": "job-wall",
        "cell_id": cell.cell_id,
        "plan_sha256": "a" * 64,
        "result_identity": "b" * 64,
    }
    context = MeasurementContext(
        root=fake.root,
        store=store,
        bundle=bundle,
        plan=plan,
        cell=cell,
        profile=profile,
        expected=scope,
        binding={"engine_id": cell.engine_id},
        lock={},
        worker=worker,
        attempt_id="attempt-wall",
        session_start=healthy_boundary(),
    )
    record_point(context)
    return context, measurement_samples.sample_scope(context)


def test_should_replay_joined_wall_interruption_when_its_partial_report_is_malformed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a prepared records-only bundle whose sample times out with malformed partial report
    fake = records_repository(tmp_path)
    bind_records_runtime(monkeypatch)
    monkeypatch.setenv("FAKE_BENCH_LOG", os.fspath(fake.log))
    cell = load_plan(fake.root, fake.plan).cells[0]
    route = require_object(cell.route_binding, "route")
    executable = Path(str(require_array(route["argv"], "argv")[0]))
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    _size, digest = descriptor_identity(descriptor)
    position: JsonObject = {"stage": "calibration", "ordinal": 0}
    try:
        with closing(FileStore(fake.root / "build/benchmark")) as store:
            bundle = store.create_directory(Path("work/wall-interrupt"))
            with WorkerClient(descriptor, digest, bundle, measure=False) as worker:
                context, resolved_scope = _prepare_wall_context(fake, store, worker, bundle)
                sample_id = derived_sample_id(resolved_scope, position)
                sample = bundle / "samples" / sample_id

                # When: run_recorded_sample records the wall interruption and disposes leased states
                with pytest.raises(AdaptiveLimitError, match="wall_time_seconds"):
                    run_recorded_sample(
                        context,
                        resolved_scope,
                        position,
                        2,
                        lambda binding: _write_malformed_interruption(
                            context, sample, sample_id, binding
                        ),
                    )

                # Then: durable state-record is interrupted, preserves malformed bytes, and replays
                record = load_json(sample / "state-record.json", "record")
                request = load_json(sample / "request.json", "request")
                assert (
                    record["status"] == "interrupted"
                    and record["launch_status"] == "terminal_response"
                    and record["cleanup"] == "eligible_after_record"
                )
                assert record["last_training_loss"] == {
                    "status": "not_measured",
                    "reason": "engine_report_not_available",
                }
                assert (sample / "outputs/report.json").read_bytes() == b"TEST_ONLY malformed"
                assert not list((sample / "inputs").iterdir())
                initial = load_json(bundle / "preparation/outputs/report.json", "initial")
                verify_sample_record(bundle, sample, request, initial, context.profile)

                # And: planted promotion of interrupted record to succeeded refuses fail-closed
                tampered = dict(record, status="succeeded")
                (sample / "state-record.json").write_bytes(canonical_json_bytes(tampered))
                with pytest.raises(BenchmarkError) as err_tamper:
                    verify_sample_record(bundle, sample, request, initial, context.profile)
                assert err_tamper.value.code == "BENCH_MEMORY_RECORD"
                assert str(err_tamper.value) == "memory sidecar identity or readings differ"
    finally:
        os.close(descriptor)
