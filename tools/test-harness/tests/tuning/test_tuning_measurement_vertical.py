"""New full ordinary point/bundle controls with a fake engine; no native/GPU/math proof."""

from __future__ import annotations

import copy
import time
from contextlib import closing
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import stub_build
from benchmark_measurement_support import (
    create_measurement_repository,
    measurement_parameters,
    synthetic_fitness,
)
from benchmark_source_support import declare_synthetic_inputs
from benchmark_support import FakeRepository, _git_executable, file_digest, run_git
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.comparison.comparison_inputs import (
    ComparisonArm,
    ComparisonRequest,
    _arm_source,
    prepare_comparison,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.measurement import measurement_execution, measurement_routes
from kamerton_benchmark.measurement.measurement_parameters import STATE_RECORDS_MODE
from kamerton_benchmark.measurement.measurement_report import measurement_campaign
from kamerton_benchmark.models import BenchmarkPlan, load_plan
from kamerton_benchmark.publication.wall_observation import ObservedSessionError
from kamerton_benchmark.repeatability.assessment import (
    MINIMUM_INDEPENDENT_EXECUTIONS,
    assess_samples,
)
from kamerton_benchmark.results.execution import run_job
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.storage.queue_authority import machine_lock
from kamerton_benchmark.storage.queue_control import find_queue_cell
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.session_evidence import EXCHANGE_INDEX, read_session_evidence
from kamerton_benchmark.tuning.tuning_invocation import tuning_positions
from kamerton_benchmark.tuning.tuning_parameters import context_total_work, tuning_context
from kamerton_benchmark.tuning.tuning_plan import arm_memory_results, invocation_context
from ordinary_session_test_support import fake_session_source


@pytest.mark.parametrize(
    "transport",
    [
        "startup_inclusive",
        "ordinary_session",
        "ordinary_session_one_step",
        "ordinary_session_peak",
        "ordinary_session_repeat",
        "ordinary_session_unstable",
    ],
    ids=[
        "case-0-startup-inclusive",
        "case-1-ordinary-session",
        "case-2-ordinary-session-one-step",
        "post-score-peak",
        "two-independent-session-completions",
        "failed-warmup-load-custody",
    ],
)
def test_should_publish_and_replay_complete_tuning_point_bundle_when_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
) -> None:
    # Given: explicit synthetic builder/source declarations and existing ordinary fake receipts.
    # Git-object replay uses the host locator; ordinary workers retain their declared closed env.
    monkeypatch.setenv("PATH", str(_git_executable().parent))
    one_step = transport.endswith("_one_step")
    peak = transport.endswith("_peak")
    repeat = transport.endswith("_repeat")
    unstable = transport.endswith("_unstable")
    transport = (
        transport.removesuffix("_one_step")
        .removesuffix("_peak")
        .removesuffix("_repeat")
        .removesuffix("_unstable")
    )
    fake, plan, source = _synthetic_case(tmp_path, transport)
    config, declaration = _prepare_point_declaration(fake, transport, one_step, source)
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    monkeypatch.setattr(measurement_execution, "measurement_boundary", synthetic_fitness)
    monkeypatch.setattr(
        measurement_execution,
        "session_start_boundary",
        lambda _root, cell, lock, _parameters: synthetic_fitness(
            cell.requested_execution, {}, lock
        ),
    )
    # When: preparation, supervision and publication run without a correctness repeat.
    with (
        closing(FileStore(fake.root / "build/benchmark")) as store,
        machine_lock(tmp_path / "machine.lock") as lock,
    ):
        declaration.update(
            comparison_id="point-host-control", measurement_lock=lock, wall_budget_evidence=None
        )
        samples: list[JsonObject] = []
        for index in range(MINIMUM_INDEPENDENT_EXECUTIONS if repeat else 1):
            context = invocation_context(
                declaration,
                ("arm_memory" if peak else "pilot", 0 if one_step else 2 + index, "baseline"),
                deadline=time.perf_counter_ns() + 60_000_000_000,
                warm=1 if unstable else 3 if transport == "ordinary_session" else 0,
            )
            if unstable:
                store.create_once_json(
                    store.work_path / "unrelated.incomplete/samples/rogue" / EXCHANGE_INDEX,
                    {"TEST_ONLY_UNRELATED": True},
                )
                with pytest.raises(ObservedSessionError) as failure:
                    _run_point(fake, plan, store, lock, context)
                _verify_failed_point(store, failure.value)
                return
            bundle = _run_point(fake, plan, store, lock, context)
            # Then: replay authenticates each completion before the next synthetic invocation.
            _verify_point(bundle, int(str(config["fixed_work_count"])), (transport, one_step, peak))
            if repeat:
                raw = load_json(bundle / "raw.json", "independent point")
                samples.append(
                    require_object(require_object(raw["tuning"], "tuning")["sample"], "sample")
                )
        if repeat:
            _verify_repeated_completions(samples)


def _prepare_point_declaration(
    fake: FakeRepository, transport: str, one_step: bool, source: JsonObject
) -> tuple[JsonObject, JsonObject]:
    """Authenticate the same synthetic tuning declaration for success and failure controls."""
    config: JsonObject = {
        "mode": "tuning_v1",
        "purpose": "before",
        "baseline_selection": "frozen_before",
        "fixed_work_count": 2,
        "pilot_block_count": 4,
        "minimum_scored_blocks": 4,
        "wall_budget_seconds": 60,
        "one_step_check": one_step,
        "selection_history": [],
        "transport": transport,
        "warmup": {"batch_work_count": 1, "calibration_work_count": 3}
        if transport == "ordinary_session"
        else None,
    }
    config_path = fake.root / "build/test-tuning.json"
    config_path.write_bytes(canonical_json_bytes(config))
    arm = ComparisonArm(fake.root, fake.plan)
    declaration, _plans = prepare_comparison(
        ComparisonRequest(arm, arm, None, 0, "point-host-control", _git_executable(), config_path)
    )
    assert (
        require_object(require_object(declaration["arms"], "arms")["baseline"], "arm")["source"]
        == source
    )
    return config, declaration


def _verify_repeated_completions(samples: list[JsonObject]) -> None:
    assert assess_samples(samples)["status"] == "matched"
    sessions = [
        require_object(
            require_object(sample["repeatability_fingerprint"], "fingerprint")["invocation"],
            "invocation",
        )["session_id"]
        for sample in samples
    ]
    assert len({str(nonce) for nonce in sessions}) == MINIMUM_INDEPENDENT_EXECUTIONS


def _verify_failed_point(store: FileStore, error: ObservedSessionError) -> None:
    """The actual failed attempt retains this READY without a completed sample or score."""
    observation = error.observation
    job_id, cell_id = str(observation["job_id"]), str(observation["cell_id"])
    attempt = str(find_queue_cell(store.load_queue(), job_id, cell_id)["attempt_id"])
    terminal = load_json(store.attempts_path / f"{attempt}.json", "failed terminal", canonical=True)
    assert (
        terminal["status"] == "failed"
        and terminal["error_code"] == error.code == "BENCH_TUNING_BUDGET"
    )
    assert isinstance(error.__cause__, BenchmarkError) and str(error) == str(error.__cause__)
    assert error.__cause__ is not error
    assert terminal["load_to_ready"] == [observation]
    assert observation["measurement_claim"] == "none" and observation["status"] == "observed"
    assert observation["engine_id"] == "dotnet_educational" and observation["stage"] == "pilot"
    references = require_array(terminal["partial_evidence"], "partial evidence")
    assert sorted(canonical_json_bytes(value) for value in references) == sorted(
        canonical_json_bytes(value) for value in error.evidence
    )
    assert all(
        "unrelated.incomplete" not in str(require_object(value, "reference")["path"])
        for value in references
    )
    error.verify(store.root, job_id, attempt)
    for wrong_job, wrong_attempt in (("another-job", attempt), (job_id, "another-attempt")):
        with pytest.raises(BenchmarkError, match="failed session READY custody differs"):
            error.verify(store.root, wrong_job, wrong_attempt)
    for field, value in (
        ("request_id", "other-request"),
        ("session_id", "other-session"),
        ("observation", {}),
        ("ready_reference", {}),
    ):
        changed = ObservedSessionError(error, [{**observation, field: value}], error.evidence)
        with pytest.raises(BenchmarkError, match="failed session"):
            changed.verify(store.root, job_id, attempt)
    ready_path = store.root / str(
        require_object(observation["ready_reference"], "READY reference")["path"]
    )
    ready = read_session_evidence(ready_path.parent, sealed=False)[0].record
    assert observation["observation"] == ready["load_wall_observation"]
    assert not (ready_path.parent / "session-trace.json").exists()
    assert not (ready_path.parent / "outputs/report.json").exists()


def _run_point(
    fake: FakeRepository,
    plan: BenchmarkPlan,
    store: FileStore,
    lock: JsonObject,
    context: JsonObject,
) -> Path:
    ordinal = str(context["ordinal"])
    added, _changed = store.add_job(
        plan,
        expected_revision=int(str(store.load_queue()["revision"])),
        client_request_id="tuning-add-" + ordinal,
    )
    job = next(value for value in store.jobs() if value["job_id"] == added["job_id"])
    attempt = store.begin_attempt(
        str(job["job_id"]),
        expected_revision=int(str(store.load_queue()["revision"])),
        client_request_id="tuning-run-" + ordinal,
        retry_abandoned=False,
    )
    result = run_job(
        fake.root,
        store,
        job,
        attempt,
        retry_abandoned=False,
        acquired_lock=lock,
        adaptive_context=context,
    )
    return store.root / str(require_array(result["result_bundles"], "bundles")[0])


def _verify_point(bundle: Path, expected_work: int, control: tuple[str, bool, bool]) -> None:
    transport, one_step, peak = control
    receipt = verify_result_bundle(bundle)
    raw = load_json(bundle / "raw.json", "raw", canonical=True, document_kind="raw")
    report = load_json(bundle / "report.json", "report", canonical=True, document_kind="report")
    assert receipt["engine_executed"] is False
    assert raw["pairs"] == raw["warmup"] == raw["correctness_samples"] == []
    metadata = require_object(raw["tuning"], "tuning")
    if peak:
        assert metadata["sample"] is None
        sample = require_object(require_object(raw["memory_run"], "memory run")["sample"], "sample")
    else:
        sample = require_object(metadata["sample"], "sample")
    tuning_report = require_object(report["tuning"], "tuning")
    if transport == "ordinary_session" and not peak:
        load = require_object(require_array(report["load_to_ready"], "session loads")[0], "load")
        assert (load["sample_id"], load["request_id"], load["observation"], load["status"]) == (
            sample["sample_id"],
            sample["request_id"],
            sample["load_to_ready"],
            "observed",
        )
    else:
        assert "load_to_ready" not in report
    assert require_object(report["repeatability"], "point repeats")["status"] == "not_assessed"
    fingerprint = require_object(sample["repeatability_fingerprint"], "bound output fingerprint")
    invocation = require_object(fingerprint["invocation"], "observed exchange")
    assert invocation["basis"] == "observed_worker_exchange_not_process_identity"
    assert (invocation["session_id"] is not None) is (transport == "ordinary_session" and not peak)
    assert sample["step_count"] == (5 if transport == "ordinary_session" else 2)
    assert tuning_report["completed_work"] == (sample["step_count"] if peak else expected_work)
    if peak:
        assert tuning_report["duration_ns"] is None
        assert tuning_report["scope"] == "untimed_arm_memory"
        assert sample["duration_ns"] is None
    else:
        point = load_json(bundle / "state-point.json", "point intent", canonical=True)
        assert point["peak_memory_run"] == {
            "status": "not_measured",
            "reason": "deferred_to_separate_comparison_arm_memory_after_final_score",
        }
    assert require_object(tuning_report["correctness"], "correctness")["status"] == "not_verified"
    sample_record = load_json(
        bundle / "samples" / str(sample["sample_id"]) / "state-record.json",
        "external sample observation",
        canonical=True,
    )
    memory = require_object(sample_record["memory"], "external memory")
    assert "observation" in memory
    assert memory["artifact"] in require_array(sample["artifact_files"], "sample files")
    assert ("memory_run" in raw) is (one_step or peak)
    if one_step or peak:
        assert require_object(raw["memory_run"], "memory run")["step_count"] == (
            1 if one_step else sample["step_count"]
        )
    else:
        assert (
            require_object(tuning_report["supplemental_run"], "supplemental")["status"]
            == "not_measured"
        )
        assert "memory_observations" not in report
    assert report["qualification"] == "unqualified" and report["publication_eligible"] is False
    if one_step:
        assert (
            require_object(tuning_report["one_step_identity"], "one step")["status"] == "observed"
        )
    _verify_tuning_guards(raw, one_step=one_step, peak=peak)
    _verify_public_report(report)


def _verify_tuning_guards(raw: JsonObject, *, one_step: bool, peak: bool) -> None:
    """Plant one error AFTER the actual unmutated point has passed full ordinary replay."""
    missing = copy.deepcopy(raw)
    if one_step or peak:
        missing.pop("memory_run")
    else:
        missing["memory_run"] = {}
    with pytest.raises(BenchmarkError) as memory_failure:
        tuning_positions(missing)
    assert memory_failure.value.code == "BENCH_TUNING_MEMORY"
    identity = copy.deepcopy(raw)
    require_object(identity["tuning"], "metadata")["one_step_identity"] = (
        None if one_step else {"TEST_ONLY": "ineligible check claim"}
    )
    with pytest.raises(BenchmarkError) as identity_failure:
        tuning_positions(identity)
    assert identity_failure.value.code == "BENCH_TUNING_ONE_STEP"
    context = copy.deepcopy(
        require_object(require_object(raw["tuning"], "metadata")["context"], "context")
    )
    context["memory_work_count"] = context_total_work(context) if one_step else 1
    with pytest.raises(BenchmarkError) as count_failure:
        tuning_context(context)
    assert count_failure.value.code == "BENCH_TUNING_CONTEXT"
    if peak:
        actual: JsonObject = {"raw": raw, "ordinal": 0, "bundle": "TEST_ONLY_ACTUAL_POINT"}
        with pytest.raises(BenchmarkError, match="duplicate arm peak-memory attempt"):
            arm_memory_results([actual, actual])


def _verify_public_report(report: JsonObject) -> None:
    validate_public_document(
        Path(__file__).resolve().parents[4],
        "command-envelope.schema.json",
        {
            "schema": COMMAND_SCHEMA,
            "command": "report",
            "status": "success",
            "errors": [],
            "data": measurement_campaign([report]),
        },
    )
    # Start from the real emitted, admitted report; reject adjacent open/type drift.
    for section, field, value in (
        ("context", "unknown_field", True),
        ("context", "ordinal", "0"),
        ("empty_handshake", "unknown_field", True),
        ("empty_handshake", "duration_ns", "1"),
    ):
        mutated = copy.deepcopy(report)
        tuning = require_object(mutated["tuning"], "tuning")
        selected = (
            require_array(tuning[section], "handshakes")[0]
            if section == "empty_handshake"
            else tuning[section]
        )
        require_object(selected, "target")[field] = value
        with pytest.raises(BenchmarkError, match="validation failed"):
            validate_public_document(
                Path(__file__).resolve().parents[4],
                "command-envelope.schema.json",
                {
                    "schema": COMMAND_SCHEMA,
                    "command": "report",
                    "status": "success",
                    "errors": [],
                    "data": measurement_campaign([mutated]),
                },
            )


def _synthetic_case(
    tmp_path: Path, transport: str
) -> tuple[FakeRepository, BenchmarkPlan, JsonObject]:
    parameters = measurement_parameters(tmp_path / "machine.lock")
    parameters["state_retention"] = STATE_RECORDS_MODE
    fake = create_measurement_repository(tmp_path, parameters=parameters)
    plan_document = load_json(fake.plan, "plan")
    cell = require_object(require_array(plan_document["cells"], "cells")[0], "cell")
    engine = str(cell["engine_id"])
    host = Path(
        str(require_array(require_object(cell["route_binding"], "route")["argv"], "argv")[0])
    )
    host.write_text(
        fake_session_source(
            host.read_text(), "slow" if transport == "ordinary_session" else "good"
        ),
        encoding="utf-8",
    )
    build_outputs = require_object(cell["route_binding"], "route")["build_outputs"]
    require_object(require_array(build_outputs, "build outputs")[0], "fake host").update(
        byte_count=host.stat().st_size, sha256=file_digest(host)
    )
    fake.plan.write_bytes(canonical_json_bytes(plan_document))
    declare_synthetic_inputs(fake.root, engine)
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "explicit234fake-source-and-receipts")
    plan = load_plan(fake.root, fake.plan)
    source = _arm_source(fake.root, plan, _git_executable())
    return fake, plan, source
