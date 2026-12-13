"""Live supervised engine + grandchild tests for the training step safety limit."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import jsonschema
import pytest
from benchmark_measurement_support import healthy_boundary
from benchmark_train_support import create_training_repository
from kamerton_benchmark.forward_session.collection import ExecuteSample
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine.machine_identity import observe_machine_identity
from kamerton_benchmark.measurement.measurement_admission import probe_route
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_report import RAW_SCHEMA
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan, load_plan
from kamerton_benchmark.storage.queue_authority import machine_lock
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_benchmark.train_session.collection import TrainSessionCollector
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from kamerton_benchmark.train_session.report import derive_train_session_report
from ordinary_preparation_support import prepare_training, tiny_profile_reference

from train_session.test_train_session_end_to_end import (
    _fast_train_parameters,
    _run_sample_callback,
    _synthetic_binding,
    _timed_cyclic_engine_source,
)

_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED_STEP_SAFETY_REASON = "stopped at the step safety limit"
_EXPECTED_TERMINATED_STATUS = "linux_subreaper_procfs_survivors_terminated"
_EXPECTED_RETAINED_SCORED = 2
_EXPECTED_RETAINED_INTERVALS = 6
_EXPECTED_SESSIONS_ON_THIRD_STOP = 4
_STEP_LIMIT_OVERRIDE = 1
_EXPECTED_PID_COUNT = 2
_REPORT_IDENTITY_FIELDS = (
    "job_id",
    "attempt_id",
    "campaign_id",
    "plan_id",
    "plan_sha256",
    "cell_id",
    "declared_cell_ids",
    "decision_digests",
)


def _pid_alive(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_bytes()
    except FileNotFoundError, ProcessLookupError:
        return False
    state = raw[raw.rfind(b")") + 2 :].split()[0]
    return state not in {b"Z", b"X", b"x"}


def _hanging_child_engine_source(
    original: str, *, pid_log: Path, stall_on_session: int, emit_oom_stderr: bool = False
) -> str:
    """Cyclic engine that spawns a sleeper grandchild and blocks in RUN(1) on session N."""
    base = _timed_cyclic_engine_source(original, step_delay_s=0.005)
    open_target = "        completed = 0"
    assert open_target in base
    session_counter_file = str(pid_log.with_suffix(".sessions"))
    open_hook = (
        f"        import pathlib as _pl, subprocess as _sp\n"
        f"        _counter_file = _pl.Path({session_counter_file!r})\n"
        f"        _session_no = int(_counter_file.read_text()) + 1 "
        f"if _counter_file.exists() else 1\n"
        f"        _counter_file.write_text(str(_session_no))\n"
        f"        _stall_session = {stall_on_session!r}\n"
        f"        completed = 0"
    )
    patched = base.replace(open_target, open_hook, 1)
    indent = " " * 16
    run_target = f'{indent}completed += cmd["work_count"]'
    assert run_target in patched
    oom_line = (
        f'{indent}    _cs_sys.stderr.write("RuntimeError: HIP out of memory\\n")\n'
        f"{indent}    _cs_sys.stderr.flush()\n"
        if emit_oom_stderr
        else ""
    )
    sleeper = "import time; time.sleep(60)"
    run_hook = (
        f'{indent}if _stall_session and _session_no == _stall_session and cmd["work_count"] == 1:\n'
        f"{oom_line}"
        f'{indent}    _child = _sp.Popen([_cs_sys.executable, "-c", {sleeper!r}])\n'
        f'{indent}    _pl.Path({str(pid_log)!r}).write_text(f"{{os.getpid()}},{{_child.pid}}\\n")\n'
        f"{indent}    time.sleep(60)\n"
        f"{run_target}"
    )
    return patched.replace(run_target, run_hook, 1)


def _validate_train_schema_def(document: JsonObject, definition: str) -> None:
    schema = json.loads((_ROOT / "benchmarks/schemas/command-envelope.schema.json").read_bytes())
    wrapper = {"$defs": schema["$defs"], "$ref": f"#/$defs/{definition}"}
    jsonschema.Draft202012Validator(wrapper).validate(document)


def _patch_fake_engine(
    root: Path, *, pid_log: Path, stall_on_session: int, emit_oom_stderr: bool = False
) -> Path:
    executable = (
        root
        / "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0"
        / "kamerton-engine-dotnet_educational"
    )
    executable.write_text(
        _hanging_child_engine_source(
            executable.read_text(encoding="utf-8"),
            pid_log=pid_log,
            stall_on_session=stall_on_session,
            emit_oom_stderr=emit_oom_stderr,
        ),
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return executable


def _make_sample_executor(
    store: FileStore, bundle: Path, execution: JsonObject, launched_sessions: list[int]
) -> ExecuteSample:
    counter = [0]
    inner = _run_sample_callback(store, bundle, execution, counter)

    def execute_sample(
        sample_ctx: MeasurementContext,
        scope: JsonObject,
        position: JsonObject,
        work_limit: int,
    ) -> JsonObject:
        launched_sessions.append(counter[0])
        sample = inner(sample_ctx, scope, position, work_limit)
        sample["environment_diagnostics"] = {
            **require_object(
                require_object(sample["utilization"], "util")["environment_diagnostics"],
                "env",
            ),
            "poll_count": 1,
            "mains_online_throughout": True,
            "profile_assessable": True,
            "profile_values": ["performance"],
        }
        return sample

    return execute_sample


def _build_step_limit_raw(
    observations: JsonObject,
    cell_id: str,
    binding: JsonObject,
    execution: JsonObject,
    params: JsonObject,
) -> JsonObject:
    return {
        **observations,
        "schema": RAW_SCHEMA,
        "job_id": "job-step-safety",
        "attempt_id": "att-step-safety",
        "campaign_id": "camp-step-safety",
        "plan_id": "step-safety-plan",
        "plan_sha256": "a" * 64,
        "cell_id": cell_id,
        "declared_cell_ids": [cell_id],
        "decision_digests": {"MEAS-001": "b" * 64},
        "report_kind": "benchmark",
        "binding": binding,
        "requested_execution": execution,
        "measurement_parameters": params,
        "timing_scope": "ordinary_session_completed_work_batch_external_ack",
        "session_start": {
            **healthy_boundary(),
            "machine": observe_machine_identity(None),
            "source_checkout": {"commit": None, "consumed_tree": None},
        },
    }


def _step_limit_params(*, slow_single_step: bool) -> JsonObject:
    params = _fast_train_parameters()
    budget = require_object(params["session_time_budget"], "budget")
    budget["step_safety_limit_seconds"] = _STEP_LIMIT_OVERRIDE
    if slow_single_step:
        budget["warm_round_target_ns"] = 1_000_000
        budget["warm_minimum_ns"] = 1_000_000
        budget["warm_maximum_ns"] = 2_000_000
        budget["target_duration_ns"] = 1_000_000
    return params


def _prepare_collector_profile(
    fake_root: Path,
    storage: StorageContext,
    cell: BenchmarkCell,
    client: WorkerClient,
    *,
    binding: JsonObject,
) -> JsonObject:
    store, bundle = storage
    probe_route(storage, cell, client, binding)
    prepare_training(
        fake_root,
        store,
        bundle,
        replace(cell, training_profile=tiny_profile_reference(fake_root)),
        client,
    )
    profile = require_object(json.loads((bundle / "profile.json").read_bytes()), "profile")
    step_ref: JsonObject = {
        "input": {"byte_count": 16, "sha256": "1" * 64},
        "target": {"byte_count": 13, "sha256": "2" * 64},
    }
    profile["steps"] = [step_ref, step_ref]
    (bundle / "profile.json").write_bytes(canonical_json_bytes(profile))
    return profile


def _build_collector_context(
    storage: StorageContext,
    cell: BenchmarkCell,
    client: WorkerClient,
    *,
    docs: tuple[JsonObject, JsonObject, JsonObject, JsonObject],
) -> MeasurementContext:
    store, bundle = storage
    params, profile, binding, lock = docs
    plan_obj = cast(
        BenchmarkPlan,
        SimpleNamespace(
            plan_id="step-safety-plan",
            report_kind="benchmark",
            measurement_parameters=params,
        ),
    )
    return MeasurementContext(
        root=_ROOT,
        store=store,
        bundle=bundle,
        plan=plan_obj,
        cell=cell,
        profile=profile,
        expected={
            "job_id": "job-step-safety",
            "plan_id": "step-safety-plan",
            "cell_id": cell.cell_id,
            "result_identity": "c" * 64,
        },
        binding=binding,
        lock=lock,
        worker=client,
        attempt_id="att-step-safety",
        session_start=healthy_boundary(),
    )


@dataclass(frozen=True, slots=True)
class _LiveStalledRunSpec:
    bundle_name: str
    report_schema: str
    stall_on_session: int
    emit_oom_stderr: bool = False


def _run_stalled_collector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: JsonObject,
    spec: _LiveStalledRunSpec,
) -> tuple[Path, JsonObject, JsonObject, list[int], list[int]]:
    pid_log = tmp_path / "stalled-pids.txt"
    source_parent = tmp_path / "repo"
    source_parent.mkdir()
    fake = create_training_repository(source_parent)
    executable = _patch_fake_engine(
        fake.root,
        pid_log=pid_log,
        stall_on_session=spec.stall_on_session,
        emit_oom_stderr=spec.emit_oom_stderr,
    )
    cell = load_plan(fake.root, fake.plan).cells[0]
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    size, digest = descriptor_identity(descriptor)
    binding = _synthetic_binding(cell.engine_id, cell.backend_id, digest, size)
    store = FileStore(tmp_path / "state")
    bundle = store.create_directory(Path(spec.bundle_name))
    launched_sessions: list[int] = []
    try:
        with monkeypatch.context() as env:
            env.setenv("FAKE_BENCH_LOG", os.fspath(fake.log))
            with machine_lock(tmp_path / "shared.lock") as lock:
                with WorkerClient(descriptor, digest, bundle, measure=False) as client:
                    client.disable_utilization_for_qualification()
                    storage = StorageContext(store=store, directory=bundle)
                    profile = _prepare_collector_profile(
                        fake.root, storage, cell, client, binding=binding
                    )
                    ctx = _build_collector_context(
                        storage, cell, client, docs=(params, profile, binding, lock)
                    )
                    observations = TrainSessionCollector(
                        ctx,
                        {},
                        _make_sample_executor(
                            store, bundle, cell.requested_execution, launched_sessions
                        ),
                        lambda _e, _b, _l: healthy_boundary(),
                    ).collect()
                # Strictly BEFORE releasing machine_lock, both engine and grandchild must be gone.
                pids = [
                    int(part) for part in pid_log.read_text(encoding="utf-8").strip().split(",")
                ]
                assert len(pids) == _EXPECTED_PID_COUNT
                assert not _pid_alive(pids[0]) and not _pid_alive(pids[1])
        raw = _build_step_limit_raw(
            observations, cell.cell_id, binding, cell.requested_execution, params
        )
        verify_train_session_metadata(bundle, raw)
        report = derive_train_session_report(raw, spec.report_schema, _REPORT_IDENTITY_FIELDS)
        return tmp_path / "state" / spec.bundle_name, raw, report, launched_sessions, pids
    finally:
        store.close()
        os.close(descriptor)


def _run_step_limit_collector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stall_on_session: int,
    slow_single_step: bool = False,
    emit_oom_stderr: bool = False,
) -> tuple[Path, JsonObject, JsonObject, list[int]]:
    bundle_path, raw, report, launched_sessions, _pids = _run_stalled_collector(
        tmp_path,
        monkeypatch,
        _step_limit_params(slow_single_step=slow_single_step),
        _LiveStalledRunSpec(
            bundle_name="step-safety-point",
            report_schema="kamerton.benchmark-cell-report/v1",
            stall_on_session=stall_on_session,
            emit_oom_stderr=emit_oom_stderr,
        ),
    )
    _validate_train_schema_def(
        require_object(
            require_object(raw["train_session"], "train_session")["step_safety_stop"],
            "step_safety_stop",
        ),
        "trainSessionStepSafetyStop",
    )
    return bundle_path, raw, report, launched_sessions


def test_should_reap_descendants_before_lock_release_when_calibration_hits_step_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a live supervised engine + grandchild writing an OOM line then stalling in calibration
    stall_session = 1
    # When: calibration RUN(1) hits the 1 s step safety limit
    bundle, raw, report, launched = _run_step_limit_collector(
        tmp_path, monkeypatch, stall_on_session=stall_session, emit_oom_stderr=True
    )

    # Then: point stops cleanly as step_safety_limit (never misclassified as OOM) with 0 scored runs
    assert len(launched) == 1
    meta = require_object(raw["train_session"], "train_session")
    _validate_train_schema_def(meta, "trainSessionMetadata")
    assert meta["outcome"] == "unmeasurable_within_plan_limits"
    assert meta["limit_reason"] == "step_safety_limit"
    assert meta["calibration"] is None and meta["intervals"] == []
    stop = require_object(meta["step_safety_stop"], "step_safety_stop")
    assert (stop["stage"], stop["ordinal"], stop["limit_seconds"]) == (
        "calibration",
        0,
        _STEP_LIMIT_OVERRIDE,
    )
    assert stop["reason"] == _EXPECTED_STEP_SAFETY_REASON
    terminal_doc = load_json(
        bundle / str(require_object(stop["terminal_record"], "t")["path"]), "t", canonical=True
    )
    assert terminal_doc["code"] == "BENCH_SESSION_TIMEOUT"
    assert terminal_doc["descendant_cleanup_status"] == _EXPECTED_TERMINATED_STATUS
    assert _EXPECTED_STEP_SAFETY_REASON in str(report["reason"])
    assert require_object(report["training_speed"], "speed")["status"] == "not_measured"

    # And: omitting step_safety_stop fails closed in both replay and schema validation
    tampered_no_stop = deepcopy(raw)
    require_object(tampered_no_stop["train_session"], "ts").pop("step_safety_stop")
    with pytest.raises(BenchmarkError, match="step_safety_stop") as err_missing:
        verify_train_session_metadata(bundle, tampered_no_stop)
    assert err_missing.value.code == "BENCH_SCHEMA_FIELDS"
    with pytest.raises(jsonschema.ValidationError, match="step_safety_stop"):
        _validate_train_schema_def(
            require_object(tampered_no_stop["train_session"], "ts"), "trainSessionMetadata"
        )


def test_should_retain_earlier_scored_intervals_when_later_session_hits_step_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a slow single-step point where calibration + 2 scored sessions succeed
    stall_session = 4
    # When: scored session #3 stalls in RUN(1) past the 1 s step safety limit
    _bundle, raw, report, launched = _run_step_limit_collector(
        tmp_path, monkeypatch, stall_on_session=stall_session, slow_single_step=True
    )

    # Then: exactly 4 sessions ran (calibration + 2 scored + 1 stopped), retaining earlier intervals
    assert len(launched) == _EXPECTED_SESSIONS_ON_THIRD_STOP
    meta = require_object(raw["train_session"], "train_session")
    assert meta["outcome"] == "scored_outside_plan_limits"
    assert meta["limit_reason"] == "step_safety_limit"
    assert len(require_array(meta["intervals"], "intervals")) == _EXPECTED_RETAINED_SCORED
    stop = require_object(meta["step_safety_stop"], "step_safety_stop")
    assert (stop["stage"], stop["ordinal"], stop["reason"]) == (
        "score",
        _EXPECTED_RETAINED_SCORED,
        _EXPECTED_STEP_SAFETY_REASON,
    )
    assert _EXPECTED_STEP_SAFETY_REASON in str(report["reason"])
    assert require_object(report["training_speed"], "speed")["status"] == "observed"
    assert (
        len(require_array(report["interval_estimates_ns_per_step"], "estimates"))
        == _EXPECTED_RETAINED_INTERVALS
    )
