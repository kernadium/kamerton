"""End-to-end supervised worker and hardware-free replay tests for train_session."""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_measurement_support import healthy_boundary
from benchmark_train_support import create_training_repository
from cyclic_train_session_support import fake_cyclic_engine_source, prepare_cyclic_work_dir
from kamerton_benchmark.forward_session.collection import ExecuteSample
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    descriptor_identity,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_samples
from kamerton_benchmark.measurement.measurement_admission import probe_route
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_work import StorageContext
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan, load_plan
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_benchmark.train_session.collection import TrainSessionCollector
from kamerton_benchmark.train_session.parameters import TRAIN_SESSION_BASIS
from kamerton_benchmark.train_session.policy import train_point_outcome
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from kamerton_benchmark.train_session.session import (
    run_train_session_sample,
    verify_train_session_trace,
)
from ordinary_preparation_support import prepare_training, tiny_profile_reference

from train_session.train_session_projection_support import fast_train_parameters

_fast_train_parameters = fast_train_parameters

_EXPECTED_FROZEN_N_MIN = 2
_EXPECTED_E2E_INPUT_BYTES = 58
_EXPECTED_START_COUNT = 3
_EXPECTED_INTERVAL_COUNT = 9


def _timed_cyclic_engine_source(
    original: str, *, step_delay_s: float = 0.002, finish_per_step_s: float = 0.0
) -> str:
    base = fake_cyclic_engine_source(original)
    indent = " " * 16
    run_target = f'{indent}completed += cmd["work_count"]'
    run_hook = f'{indent}time.sleep({step_delay_s} * cmd["work_count"])\n{run_target}'
    patched = base.replace(run_target, run_hook, 1)
    if finish_per_step_s > 0.0:
        finish_target = f'{indent}by_name = {{item["name"]: item for item in req["inputs"]}}'
        finish_hook = f"{indent}time.sleep({finish_per_step_s} * completed)\n{finish_target}"
        patched = patched.replace(finish_target, finish_hook, 1)
    return patched


def _synthetic_binding(cell_engine: str, cell_backend: str, digest: str, size: int) -> JsonObject:
    return {
        "engine_id": cell_engine,
        "backend_id": cell_backend,
        "source_tree": "17" * 20,
        "source_commit": None,
        "source_object_format": "sha1",
        "source_input_paths": ["synthetic-only-input"],
        "spec_versions": {"test-only-spec": "1"},
        "file_format_versions": {"test-only-format": "1"},
        "protocol_versions": {"test-only-protocol": "1"},
        "executable_sha256": digest,
        "executable_byte_count": size,
        "producer_identity_sha256": hashlib.sha256(b"fake-assembly\n").hexdigest(),
        "qualification": None,
        "build_configuration": {"mode": "release"},
        "build_outputs": [],
        "environment": {},
        "gpu_device_path": None,
        "runtime_inputs": [],
        "prior_accepted_route_evidence_bound": False,
    }


def _observe_clean_boundary(_exec: JsonObject, _bind: JsonObject, _lock: JsonObject) -> JsonObject:
    return healthy_boundary()


def _run_sample_callback(
    store: FileStore, bundle: Path, execution: JsonObject, counter: list[int]
) -> ExecuteSample:
    def execute_sample(
        ctx: MeasurementContext, _scope: JsonObject, position: JsonObject, work_limit: int
    ) -> JsonObject:
        idx = counter[0]
        counter[0] += 1
        sample_id = f"{position['stage']}-{position['ordinal']}-{idx}"
        relative = Path("samples") / sample_id
        work = store.create_directory(bundle.relative_to(store.root) / relative / "outputs").parent
        prepare_cyclic_work_dir(store, bundle, work, execution, limits=(work_limit, 2))
        (work / "source-binding.json").unlink()
        response = run_train_session_sample(ctx, relative, work, measure=True)
        store.create_once_json(work / "worker-response.json", response)
        record = require_object(response["session_time_budget"], "rec")
        return {
            "ordinal": int(str(position["ordinal"])),
            "sample_id": sample_id,
            "request_id": f"req-{sample_id}",
            "step_count": int(str(record["completed_total_work"])),
            "duration_ns": response["duration_ns"],
            "timing_scope": response["timing_scope"],
            "artifact_files": [],
            "utilization": response["utilization"],
            "environment_diagnostics": {"power_source": "mains"},
            "stage": position["stage"],
            "session_context": response["session_context"],
            "session_time_budget": record,
            "session_empty": response["session_empty"],
            "preparation_to_ready": response["preparation_to_ready"],
            "load_to_ready": response["load_to_ready"],
            "finish_duration_ns": response["finish_duration_ns"],
            **(
                {"external_memory": response["external_memory"]}
                if "external_memory" in response
                else {}
            ),
        }

    return execute_sample


def _prepare_timed_fake_engine(
    tmp_path: Path, step_delay_s: float, finish_per_step_s: float
) -> tuple[Path, Path, Path, Path]:
    source_parent = tmp_path / "repo"
    source_parent.mkdir()
    fake = create_training_repository(source_parent)
    executable = (
        fake.root
        / "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0"
        / "kamerton-engine-dotnet_educational"
    )
    executable.write_text(
        _timed_cyclic_engine_source(
            executable.read_text(encoding="utf-8"),
            step_delay_s=step_delay_s,
            finish_per_step_s=finish_per_step_s,
        ),
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return fake.root, fake.plan, fake.log, executable


def _run_collector_point(
    tmp_path: Path,
    *,
    step_delay_s: float = 0.002,
    finish_per_step_s: float = 0.0,
    parameters: JsonObject | None = None,
) -> tuple[Path, JsonObject]:
    fake_root, fake_plan, fake_log, executable = _prepare_timed_fake_engine(
        tmp_path, step_delay_s, finish_per_step_s
    )
    descriptor = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    _count, digest = descriptor_identity(descriptor)
    store = FileStore(tmp_path / "state")
    bundle = store.create_directory(Path("train-session-e2e"))
    active_params = _fast_train_parameters() if parameters is None else parameters
    plan = replace(load_plan(fake_root, fake_plan), measurement_parameters=active_params)
    cell = plan.cells[0]
    binding = _synthetic_binding(cell.engine_id, cell.backend_id, digest, executable.stat().st_size)
    try:
        with pytest.MonkeyPatch.context() as env:
            env.setenv("FAKE_BENCH_LOG", os.fspath(fake_log))
            with WorkerClient(descriptor, digest, bundle, measure=False) as client:
                client.disable_utilization_for_qualification()
                probe_route(StorageContext(store=store, directory=bundle), cell, client, binding)
                prepare_training(
                    fake_root,
                    store,
                    bundle,
                    replace(cell, training_profile=tiny_profile_reference(fake_root)),
                    client,
                )
                profile = json.loads((bundle / "profile.json").read_bytes())
                profile["steps"] = [
                    {
                        "input": {"byte_count": 14, "sha256": "1" * 64},
                        "target": {"byte_count": 15, "sha256": "2" * 64},
                    },
                    {
                        "input": {"byte_count": 14, "sha256": "3" * 64},
                        "target": {"byte_count": 15, "sha256": "4" * 64},
                    },
                ]
                (bundle / "profile.json").write_bytes(canonical_json_bytes(profile))
                context = MeasurementContext(
                    root=fake_root,
                    store=store,
                    bundle=bundle,
                    plan=plan,
                    cell=cell,
                    profile=profile,
                    expected={
                        "job_id": "job-1",
                        "cell_id": cell.cell_id,
                        "result_identity": "a" * 64,
                    },
                    binding=binding,
                    lock={"lock_id": "test-lock"},
                    worker=client,
                    attempt_id="attempt-1",
                    session_start=healthy_boundary(),
                )
                execute_sample = _run_sample_callback(store, bundle, cell.requested_execution, [0])
                collector = TrainSessionCollector(
                    context,
                    {},
                    execute_sample,
                    _observe_clean_boundary,
                )
                collected = collector.collect()
                return tmp_path / "state" / "train-session-e2e", {
                    "report_kind": "benchmark",
                    "requested_execution": cell.requested_execution,
                    "measurement_parameters": active_params,
                    "binding": binding,
                    **collected,
                }
    finally:
        store.close()
        os.close(descriptor)


def test_should_collect_three_starts_and_replay_exact_when_running_train_point(
    tmp_path: Path,
) -> None:
    # Given: a temporary repository with a live supervised fake cyclic training engine
    step_delay_s = 0.002

    # When: running a complete live supervised cyclic training point on CPU
    bundle, raw = _run_collector_point(tmp_path, step_delay_s=step_delay_s, finish_per_step_s=0.0)
    metadata = require_object(raw["train_session"], "train_session")
    frozen = require_object(metadata["frozen"], "frozen")
    intervals = require_array(metadata["intervals"], "intervals")
    ext_mem = require_object(raw["external_memory"], "external_memory")
    main_mem = require_object(ext_mem["main_memory"], "main_memory")
    finish_check = require_object(metadata["finish_growth_check"], "finish_growth_check")
    rep_obs = require_object(metadata["repeatability_observation"], "repeatability_observation")

    # Then: calibration froze N >= 2, 1 short FINISH reference ran, 3 starts delivered 9 intervals
    assert int(str(frozen["N"])) >= _EXPECTED_FROZEN_N_MIN
    finish_ref = require_object(metadata["finish_reference"], "finish_reference")
    assert finish_ref["position"] == {"stage": "finish_reference", "ordinal": 0}
    assert len(intervals) == _EXPECTED_START_COUNT
    assert (
        sum(
            int(
                str(
                    require_object(
                        require_object(require_object(item, "iv")["sample"], "s")[
                            "session_time_budget"
                        ],
                        "rec",
                    )["measured_interval_count"]
                )
            )
            for item in intervals
        )
        == _EXPECTED_INTERVAL_COUNT
    )
    assert finish_check["status"] == "observed"
    assert "growth_flagged" not in finish_check
    assert "maximum_ratio" not in finish_check
    assert isinstance(finish_check["finish_growth_ratio"], str)
    train_inputs = require_object(metadata["training_inputs"], "training_inputs")
    assert train_inputs["batch_count"] == _EXPECTED_FROZEN_N_MIN
    assert int(str(train_inputs["distinct_example_count"])) >= _EXPECTED_FROZEN_N_MIN
    assert int(str(train_inputs["input_byte_count"])) == _EXPECTED_E2E_INPUT_BYTES
    assert rep_obs["declared_repeatable"] is True
    assert rep_obs["comparison_status"] == "matched"
    assert rep_obs["all_match"] is True and rep_obs["mismatch_observed"] is False
    assert ext_mem["figures_summed"] is False
    assert main_mem["status"] == "observed"
    assert (
        len(require_array(main_mem["per_session_bytes"], "per_session_bytes"))
        == _EXPECTED_START_COUNT
    )

    # And: hardware-free byte-exact replay passes cleanly
    verify_train_session_metadata(bundle, raw)

    # And: single-defect tamperings (repeatability, finish_reference, memory, frozen) are refused
    _assert_replay_tamperings_refused(bundle, raw)
    _assert_envelope_tamperings_refused(bundle, raw)
    _assert_planted_update_count_and_trace_defaults_refused(bundle, raw)


def _assert_planted_update_count_and_trace_defaults_refused(bundle: Path, raw: JsonObject) -> None:
    first_iv = require_object(
        require_array(require_object(raw["train_session"], "ts")["intervals"], "iv")[0], "iv0"
    )
    sample_id = str(require_object(first_iv["sample"], "s")["sample_id"])
    sample_dir = bundle / "samples" / sample_id
    params = require_object(raw["measurement_parameters"], "params")
    trace = json.loads((sample_dir / "session-trace.json").read_bytes())

    # Omitting prior_scored_run_ns must refuse fail-closed (no silent 0 default)
    missing_prior = deepcopy(trace)
    require_object(missing_prior["context"], "context").pop("prior_scored_run_ns")
    with pytest.raises(BenchmarkError, match="prior_scored_run_ns") as err_prior:
        verify_train_session_trace(sample_dir, missing_prior, params)
    assert err_prior.value.code == "BENCH_SESSION_REPLAY"

    # Planted mismatch: engine claims fewer updates in FINISH outputs/report.json than RUN acked
    report_path = sample_dir / "outputs/report.json"
    saved_report = report_path.read_bytes()
    tampered_report = json.loads(saved_report)
    prov = require_object(tampered_report["provenance"], "provenance")
    ue = require_object(prov["update_evidence"], "update_evidence")
    after = require_object(ue["after"], "after")
    real_completed = int(str(after["update_count"]))
    short_completed = max(1, real_completed - 2)
    after["update_count"] = str(short_completed)
    # Keep step_ordinal consistent with short_completed so ONLY the update_count join catches it
    step = require_object(require_array(prov["train_steps"], "steps")[0], "step")
    step["step_ordinal"] = f"{(short_completed - 1) % 2:08d}"
    inputs_map = {
        str(require_object(item, "in")["name"]): require_object(item, "in")
        for item in require_array(tampered_report["inputs"], "inputs")
    }
    for role in ("input", "target"):
        ref = inputs_map[f"step_{step['step_ordinal']}_{role}"]
        step[f"{role}_artifact_identity"] = {
            key: ref[key] for key in ("name", "contract_id", "media_type", "byte_count", "sha256")
        }
    report_path.write_bytes(canonical_json_bytes(tampered_report))
    try:
        with pytest.raises(BenchmarkError, match="differs from acknowledged work") as err_cnt:
            verify_train_session_trace(sample_dir, trace, params)
        assert err_cnt.value.code == "BENCH_TRAIN_COUNT"

        # Same storage size, valid report shape and unchanged work count; only the
        # retained FINISH frame tells us which parameter digest the engine acknowledged.
        replaced = json.loads(saved_report)
        weights = next(
            output for output in replaced["outputs"] if output["name"] == "next_parameters"
        )
        digest = weights["sha256"]
        weights["sha256"] = ("1" if digest[0] == "0" else "0") + digest[1:]
        replaced["provenance"]["update_evidence"]["after"]["parameters"]["sha256"] = weights[
            "sha256"
        ]
        replacement_bytes = canonical_json_bytes(replaced)
        assert len(replacement_bytes) == len(saved_report)
        report_path.write_bytes(replacement_bytes)
        with pytest.raises(BenchmarkError, match="FINISH report bytes differ") as wrong_report:
            verify_train_session_trace(sample_dir, trace, params)
        assert wrong_report.value.code == "BENCH_SESSION_REPORT"
    finally:
        report_path.write_bytes(saved_report)


def _assert_envelope_tamperings_refused(bundle: Path, raw: JsonObject) -> None:
    bad_empty = deepcopy(raw)
    empty_iv = require_object(
        require_array(require_object(bad_empty["train_session"], "ts")["intervals"], "iv")[0],
        "iv0",
    )
    require_object(empty_iv["sample"], "s")["session_empty"] = {"tampered": True}
    with pytest.raises(BenchmarkError) as err_empty:
        verify_train_session_metadata(bundle, bad_empty)
    assert err_empty.value.code == "BENCH_SESSION_REPLAY"

    first_id = str(require_object(empty_iv["sample"], "s")["sample_id"])
    worker_resp = bundle / "samples" / first_id / "worker-response.json"
    saved_bytes = worker_resp.read_bytes()
    worker_resp.unlink()
    try:
        with pytest.raises(BenchmarkError):
            verify_train_session_metadata(bundle, raw)
    finally:
        worker_resp.write_bytes(saved_bytes)


def _assert_replay_tamperings_refused(bundle: Path, raw: JsonObject) -> None:
    bad_outcome = deepcopy(raw)
    require_object(bad_outcome["train_session"], "ts")["outcome"] = (
        "unmeasurable_within_plan_limits"
    )
    with pytest.raises(BenchmarkError) as err_out:
        verify_train_session_metadata(bundle, bad_outcome)
    assert err_out.value.code == "BENCH_SESSION_REPLAY"

    bad_frozen = deepcopy(raw)
    require_object(require_object(bad_frozen["train_session"], "ts")["frozen"], "f")["N"] = 999
    with pytest.raises(BenchmarkError) as err_frozen:
        verify_train_session_metadata(bundle, bad_frozen)
    assert err_frozen.value.code == "BENCH_SESSION_REPLAY"
    assert "frozen" in str(err_frozen.value)

    bad_duration = deepcopy(raw)
    first_interval = require_object(
        require_array(require_object(bad_duration["train_session"], "ts")["intervals"], "iv")[0],
        "iv0",
    )
    require_object(first_interval["sample"], "s")["duration_ns"] = 1
    with pytest.raises(BenchmarkError) as err_dur:
        verify_train_session_metadata(bundle, bad_duration)
    assert err_dur.value.code == "BENCH_SESSION_REPLAY"
    assert "duration" in str(err_dur.value)

    bad_memory = deepcopy(raw)
    first_mem_interval = require_object(
        require_array(require_object(bad_memory["train_session"], "ts")["intervals"], "iv")[0],
        "iv0",
    )
    require_object(first_mem_interval["sample"], "s").pop("external_memory")
    with pytest.raises(BenchmarkError) as err_mem:
        verify_train_session_metadata(bundle, bad_memory)
    assert err_mem.value.code == "BENCH_SESSION_REPLAY"
    assert "steady_step_memory" in str(err_mem.value)

    bad_rep = deepcopy(raw)
    require_object(
        require_object(bad_rep["train_session"], "ts")["repeatability_observation"], "ro"
    )["declared_repeatable"] = False
    with pytest.raises(BenchmarkError) as err_rep:
        verify_train_session_metadata(bundle, bad_rep)
    assert err_rep.value.code == "BENCH_SESSION_REPLAY"
    assert "repeatability" in str(err_rep.value)

    missing_ref = deepcopy(raw)
    require_object(missing_ref["train_session"], "ts")["finish_reference"] = None
    with pytest.raises(BenchmarkError) as err_mref:
        verify_train_session_metadata(bundle, missing_ref)
    assert err_mref.value.code == "BENCH_SESSION_REPLAY"

    bad_inputs = deepcopy(raw)
    require_object(require_object(bad_inputs["train_session"], "ts")["training_inputs"], "ti")[
        "distinct_example_count"
    ] = 999_999
    with pytest.raises(BenchmarkError) as err_ti:
        verify_train_session_metadata(bundle, bad_inputs)
    assert err_ti.value.code == "BENCH_SESSION_REPLAY"


def test_should_flag_finish_growth_when_engine_defers_work_into_finish(tmp_path: Path) -> None:
    # Given: a fake engine whose FINISH sleeps proportionally to completed steps
    finish_per_step_s = 0.015

    # When: running a complete live supervised cyclic training point on CPU
    bundle, raw = _run_collector_point(
        tmp_path, step_delay_s=0.002, finish_per_step_s=finish_per_step_s
    )
    metadata = require_object(raw["train_session"], "train_session")
    finish_check = require_object(metadata["finish_growth_check"], "finish_growth_check")
    rep_obs = require_object(metadata["repeatability_observation"], "repeatability_observation")
    small_growth: JsonObject = {**finish_check, "finish_growth_ratio": "0.001"}

    # Then: FINISH growth ratio is reported without a threshold flag or changing the point outcome
    assert finish_check["status"] == "observed"
    assert "growth_flagged" not in finish_check
    assert "maximum_ratio" not in finish_check
    assert Decimal(str(finish_check["finish_growth_ratio"])) > Decimal("0.02")
    assert metadata["outcome"] == train_point_outcome(
        metadata, small_growth, rep_obs, _EXPECTED_INTERVAL_COUNT
    )
    verify_train_session_metadata(bundle, raw)
    assert canonical_json_bytes(finish_check)


def test_should_dispatch_slow_train_session_when_deadline_is_in_the_past(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a slow W=1, N=1 score-0 train_session context whose deadline_ns already elapsed
    store = FileStore(tmp_path / "state")
    called: list[bool] = []
    fake_response: JsonObject = {
        "status": "succeeded",
        "exit_code": 0,
        "duration_ns": 14_000_000_000,
        "utilization": {"status": "observed"},
        "environment_diagnostics": {"power_source": "mains"},
    }

    def _fake_run(*_args: object, **_kwargs: object) -> JsonObject:
        called.append(True)
        return fake_response

    monkeypatch.setattr(measurement_samples, "run_train_session_sample", _fake_run)
    monkeypatch.setattr(measurement_samples, "require_bound_observations", lambda *_args: None)
    try:
        bundle = store.create_directory(Path("past-deadline"))
        relative = Path("samples/score-0")
        directory = store.create_directory(Path("past-deadline") / relative)
        context = MeasurementContext(
            root=tmp_path,
            store=store,
            bundle=bundle,
            plan=cast(
                BenchmarkPlan, SimpleNamespace(measurement_parameters=_fast_train_parameters())
            ),
            cell=cast(BenchmarkCell, SimpleNamespace(timeout_seconds=10, operation="train")),
            profile={},
            expected={},
            binding={},
            lock={},
            worker=cast(WorkerClient, SimpleNamespace()),
            attempt_id="a1",
            history=[],
            deadline_ns=1,
            adaptive_context={"kind": TRAIN_SESSION_BASIS, "stage": "score", "ordinal": 0},
        )
        # When: _execute_sample dispatches the slow single-step train_session sample
        response = measurement_samples._execute_sample(
            context, relative, directory, {"stage": "score", "ordinal": 0}, measure=True
        )
        # Then: run_train_session_sample executes (no prelaunch wall kill) and persists response
        assert called == [True]
        assert response == fake_response
        assert (directory / "worker-response.json").is_file()
    finally:
        store.close()
