"""Threads used beside the forward speed, from synthetic retained records; no engine runs."""

import copy
from pathlib import Path

import pytest
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.forward_session.report import derive_session_report
from kamerton_benchmark.forward_session.thread_use import BASIS, interval_thread_use
from kamerton_benchmark.forward_session.time_budget_replay import verify_time_budget_sample
from kamerton_benchmark.forward_session.time_budget_session import verify_time_budget_trace
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.supervision.engine_cpu_time import RESOLUTION_NS, SOURCE
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import TrainExchange, TrainSessionPlan
from kamerton_benchmark.train_session.session import (
    TrainSessionOutcome,
    derive_train_session_record,
)
from train_session.test_train_session_policy import valid_train_parameters

from . import session_repo_support
from .support import time_budget_parameters
from .time_budget.test_time_budget_replay import _scored_trace
from .time_budget.test_time_budget_report import _raw, _session_raw

measured_bundle = session_repo_support.measured_bundle
_ROOT = Path(__file__).resolve().parents[4]
_SECOND_NS = 1_000_000_000
_ENGINE_CPUS: list[JsonValue] = list(range(16, 32))
_AFFINITY: JsonObject = {
    "schema": "kamerton.child-affinity-observation/v1",
    "status": "observed",
    "process_id": 4242,
    "cpus": _ENGINE_CPUS,
    "sample_count": 3,
    "consistent": True,
    "scope": "owned_root_pid_post_exec_samples_not_continuous_or_descendant_threads",
}


def _cpu_time(cpu_time_ns: int | None) -> JsonObject:
    base: JsonObject = {"source": SOURCE, "resolution_ns": RESOLUTION_NS}
    if cpu_time_ns is None:
        return {**base, "status": "unavailable", "reason": "process_exited_during_interval"}
    return {**base, "status": "observed", "cpu_time_ns": cpu_time_ns, "process_count": 1}


def _interval(cpu_time_ns: int | None, elapsed_ns: int = _SECOND_NS) -> JsonObject:
    """The per-interval record exactly as the harness derives it from a retained trace."""
    exchanges: list[JsonValue] = [
        {},
        {},
        {"duration_ns": elapsed_ns, "engine_cpu_time": _cpu_time(cpu_time_ns)},
        {},
    ]
    record: JsonObject = {"runs": [{"phase": "measured"}]}
    return require_object(interval_thread_use(exchanges, record, _AFFINITY), "thread use")


@pytest.mark.parametrize(
    "case",
    [
        pytest.param((2_970_000_000, "observed", "2.97"), id="observed"),
        pytest.param((None, "unavailable", None), id="process-exited"),
    ],
)
def test_should_divide_engine_cpu_by_measured_elapsed_when_the_run_was_observed(
    case: tuple[int | None, str, str | None],
) -> None:
    # Given: a retained measured RUN with its engine CPU observation and the engine CPU set.
    cpu_time_ns, status, threads = case
    # When: the interval's thread use is derived.
    record = _interval(cpu_time_ns)
    # Then: threads used is CPU time over elapsed time; an exit stays unavailable, never zero.
    assert record["status"] == status and record["elapsed_ns"] == _SECOND_NS
    assert record.get("threads_used") == threads and record["engine_cpus"] == _ENGINE_CPUS
    assert ("cpu_time_ns" in record) is (status == "observed")


def test_should_omit_thread_use_when_a_trace_lacks_cpu_observations() -> None:
    # Given: a measured RUN trace without an engine CPU time record.
    exchanges: list[JsonValue] = [{}, {}, {"duration_ns": _SECOND_NS}, {}]
    # When: the interval's thread use is derived.
    record = interval_thread_use(exchanges, {"runs": [{"phase": "measured"}]}, _AFFINITY)
    # Then: nothing is invented when CPU observations are absent.
    assert record is None


def _with_thread_use(raw: JsonObject, cpu_times: list[int | None]) -> JsonObject:
    changed = copy.deepcopy(raw)
    metadata = require_object(changed["forward_session"], "forward session")
    for value, cpu_time_ns in zip(
        require_array(metadata["intervals"], "intervals"), cpu_times, strict=True
    ):
        sample = require_object(require_object(value, "interval")["sample"], "sample")
        sample["engine_thread_use"] = _interval(cpu_time_ns)
    return changed


def test_should_report_median_threads_and_cpu_set_beside_speed_when_every_interval_observed() -> (
    None
):
    # Given: three scored starts whose engines kept 1.0, 2.0, and 3.0 threads busy.
    raw = _raw()
    cpu_times: list[int | None] = [step * _SECOND_NS // 2 for step in (2, 4, 6)]
    # When: the report is derived with and without the added observation.
    report = derive_session_report(_with_thread_use(raw, cpu_times), "TEST_ONLY", ())
    unchanged = derive_session_report(raw, "TEST_ONLY", ())
    # Then: the median, each start's value, the basis and the CPU set sit beside the speed.
    observation = require_object(report.pop("engine_thread_use"), "thread use")
    assert observation["status"] == "observed" and observation["median_threads_used"] == "2"
    assert observation["interval_threads_used"] == ["1", "2", "3"]
    assert observation["basis"] == BASIS
    assert observation["cpu_set"] == {"cpus": "16-31", "cpu_count": 16}
    assert observation["resolution_ns"] == RESOLUTION_NS
    # Every number already reported is unchanged; reports without CPU records carry no new field.
    assert "engine_thread_use" not in unchanged
    retained_samples = {"scored_observations", "forward_session"}
    assert {name: value for name, value in report.items() if name not in retained_samples} == {
        name: value for name, value in unchanged.items() if name not in retained_samples
    }


def test_should_withhold_the_median_when_one_interval_is_unavailable() -> None:
    # Given: two observed starts and one whose engine process exited mid-interval.
    cpu_times: list[int | None] = [_SECOND_NS, _SECOND_NS, None]
    # When: the report is derived.
    report = derive_session_report(_with_thread_use(_raw(), cpu_times), "TEST_ONLY", ())
    # Then: the point is labelled unavailable rather than summarizing a partial set.
    observation = require_object(report["engine_thread_use"], "thread use")
    assert observation["status"] == "unavailable"
    assert observation["median_threads_used"] is None
    assert require_array(observation["interval_threads_used"], "values")[-1] is None


def _mutate(report: JsonObject, fault: str) -> None:
    observation = require_object(report["engine_thread_use"], "thread use")
    interval = require_object(require_array(observation["intervals"], "intervals")[0], "interval")
    if fault == "unknown-field":
        observation["invented"] = True
    elif fault == "negative-threads":
        interval["threads_used"] = "-1"
    elif fault == "observed-without-median":
        observation["median_threads_used"] = None
    elif fault == "unavailable-as-zero":
        interval.update(status="unavailable", reason="process_exited_during_interval")
    elif fault == "malformed-cpu-set":
        observation["cpu_set"] = {"cpus": "16..31", "cpu_count": 16}


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(None, id="intact"),
        pytest.param("unknown-field", id="unknown-field"),
        pytest.param("negative-threads", id="negative-threads"),
        pytest.param("observed-without-median", id="observed-without-median"),
        pytest.param("unavailable-as-zero", id="unavailable-as-zero"),
        pytest.param("malformed-cpu-set", id="malformed-cpu-set"),
    ],
)
def test_should_accept_only_well_formed_thread_use_when_the_public_report_is_validated(
    measured_bundle: Path, fault: str | None
) -> None:
    # Given: the real producer's scored public report with thread use on every interval.
    raw = _session_raw(measured_bundle, "scored")
    raw = _with_thread_use(raw, [5 * _SECOND_NS // 2] * 3)
    report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
    assert require_object(report["engine_thread_use"], "thread use")["median_threads_used"] == "2.5"
    if fault is not None:
        _mutate(report, fault)
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }
    # When: the ordinary public validator checks the complete envelope.
    # Then: it accepts the intact record and refuses each malformed one.
    if fault is None:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    else:
        with pytest.raises(BenchmarkError, match="validation failed"):
            validate_public_document(_ROOT, "command-envelope.schema.json", envelope)


def _retained_session(
    directory: Path,
    *,
    measured_work: int = 1000,
    measured_intervals: int = 1,
    faults: tuple[int, int] | None = None,
) -> tuple[JsonObject, JsonObject, JsonObject]:
    """A policy-following scored trace whose measured RUN carries the worker's CPU record."""
    cpu = _cpu_time(2_970_000_000)
    if faults is not None:
        cpu = {**cpu, "minor_page_faults": faults[0], "major_page_faults": faults[1]}
    document = _scored_trace(
        directory,
        [300_000_000] * 30,
        measured={"engine_cpu_time": cpu},
        schedule_and_prior=(measured_intervals, 0, measured_work),
    )
    exchanges = require_array(document["exchanges"], "exchanges")
    (directory / "session-trace.json").write_bytes(canonical_json_bytes(document))
    record = verify_time_budget_trace(directory, document, time_budget_parameters())
    threads = interval_thread_use(exchanges, record, _AFFINITY)
    ready = require_object(exchanges[0], "READY")
    sample: JsonObject = {
        "session_time_budget": record,
        "session_context": document["context"],
        "session_empty": exchanges[1],
        "load_to_ready": ready["load_wall_observation"],
        "preparation_to_ready": ready["preparation_wall_observation"],
        "timing_scope": SESSION_TIMING_SCOPE,
        "engine_thread_use": threads,
    }
    response: JsonObject = {
        "session_time_budget": record,
        "duration_ns": record["measured_duration_ns"],
        "load_to_ready": ready["load_wall_observation"],
        "child_affinity_observation": _AFFINITY,
        "engine_thread_use": threads,
    }
    return sample, response, require_object(threads, "thread use")


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(None, id="intact"),
        pytest.param("changed-threads", id="changed-threads"),
        pytest.param("dropped", id="dropped"),
    ],
)
def test_should_rebuild_thread_use_from_the_trace_when_a_sample_is_replayed(
    tmp_path: Path, fault: str | None
) -> None:
    # Given: retained session bytes whose measured RUN recorded 2.97 s of engine CPU in 1 s.
    sample, response, threads = _retained_session(tmp_path)
    assert threads["threads_used"] == "2.97"
    raw: JsonObject = {
        "measurement_parameters": time_budget_parameters(),
        "report_kind": "benchmark",
    }
    if fault == "changed-threads":
        sample["engine_thread_use"] = {**threads, "threads_used": "1"}
    elif fault == "dropped":
        del sample["engine_thread_use"]
    # When: the sample is replayed against its retained trace.
    # Then: it is accepted only when its thread use equals the trace's.
    if fault is None:
        verify_time_budget_sample(tmp_path, raw, sample, response)
    else:
        with pytest.raises(BenchmarkError, match="engine thread use differs"):
            verify_time_budget_sample(tmp_path, raw, sample, response)


def test_should_report_page_faults_per_pass_beside_threads_when_the_run_counted_them() -> None:
    # Given: a measured RUN of 4 forward passes whose CPU observation counted page faults
    cpu = {**_cpu_time(2_970_000_000), "minor_page_faults": 1_001, "major_page_faults": 2}
    exchanges: list[JsonValue] = [{}, {}, {"duration_ns": _SECOND_NS, "engine_cpu_time": cpu}, {}]
    record: JsonObject = {"runs": [{"phase": "measured", "work_count": 4}]}
    # When: the interval's thread use is derived
    interval = require_object(interval_thread_use(exchanges, record, _AFFINITY), "thread use")
    # Then: the faults are reported per pass, beside threads used, from the same reads
    assert interval["threads_used"] == "2.97"
    assert interval["page_faults_per_pass"] == {"minor": "250.25", "major": "0.5"}


def test_should_omit_page_faults_when_a_retained_run_predates_them() -> None:
    # Given: a measured RUN whose CPU observation carries no fault counts
    # When: the interval's thread use is derived
    interval = _interval(2_970_000_000)
    # Then: no fault figure is invented
    assert "page_faults_per_pass" not in interval


def test_should_accept_large_measured_work_when_passes_stay_within_session_work_limit() -> None:
    # Given: a 10-second measured RUN with N = 262_144 (> 4096) and exact fault counts.
    large_work = 262_144
    cpu = {**_cpu_time(2_970_000_000), "minor_page_faults": 131_072, "major_page_faults": 1_000}
    exchanges: list[JsonValue] = [{}, {}, {"duration_ns": _SECOND_NS, "engine_cpu_time": cpu}, {}]
    record: JsonObject = {
        "session_work_limit": 2_147_483_647,
        "runs": [{"phase": "measured", "work_count": large_work}],
    }
    # When: thread use and page faults per pass are derived from the measured RUN.
    interval = require_object(interval_thread_use(exchanges, record, _AFFINITY), "thread use")
    # Then: exact Decimal division handles N > 4096, and exceeding session_work_limit refuses.
    assert interval["threads_used"] == "2.97"
    assert interval["page_faults_per_pass"] == {"minor": "0.5", "major": "0.004"}
    over_limit: JsonObject = {
        "session_work_limit": large_work,
        "runs": [{"phase": "measured", "work_count": large_work + 1}],
    }
    with pytest.raises(BenchmarkError, match="measured RUN passes"):
        interval_thread_use(exchanges, over_limit, _AFFINITY)


def test_should_replay_forward_session_thread_use_when_measured_work_exceeds_4096(
    tmp_path: Path,
) -> None:
    # Given: a 3-interval forward session with N = 262_144 and procfs page-fault counters.
    sample, response, threads = _retained_session(
        tmp_path,
        measured_work=262_144,
        measured_intervals=3,
        faults=(131_072, 262),
    )
    assert threads["page_faults_per_pass"] == {"minor": "0.5", "major": "0.001"}
    raw: JsonObject = {
        "measurement_parameters": time_budget_parameters(),
        "report_kind": "benchmark",
    }
    # When: replay verifies the retained trace against the sample and worker response.
    verify_time_budget_sample(tmp_path, raw, sample, response)
    # Then: tampering with the derived page-faults figure is still refused on replay.
    sample["engine_thread_use"] = {
        **threads,
        "page_faults_per_pass": {"minor": "0", "major": "0"},
    }
    with pytest.raises(BenchmarkError, match="engine thread use differs"):
        verify_time_budget_sample(tmp_path, raw, sample, response)


def test_should_derive_training_session_thread_use_when_measured_work_exceeds_4096() -> None:
    # Given: a real training session record with N = 262_144 (> 4096) and procfs page faults.
    large_work = 262_144
    budget = TrainTimeBudget.from_parameters(valid_train_parameters(cycle_length=2))
    plan = TrainSessionPlan("score", budget, 16_384, 6, large_work, measured_intervals=3)
    history = [
        *[TrainExchange("warm", 16_384, 500_000_000) for _ in range(6)],
        *[TrainExchange("measured", large_work, 10 * _SECOND_NS) for _ in range(3)],
    ]
    limit = 2_147_483_647
    record = derive_train_session_record(
        plan,
        history,
        TrainSessionOutcome("policy_complete", None, limit, 50_000_000, 10_000_000, "a" * 64),
    )
    cpu = {**_cpu_time(29_700_000_000), "minor_page_faults": 262_144, "major_page_faults": 0}
    exchanges: list[JsonValue] = [
        {},
        {},
        *[{} for _ in range(6)],
        {"duration_ns": 10 * _SECOND_NS, "engine_cpu_time": cpu},
        {"duration_ns": 10 * _SECOND_NS},
        {"duration_ns": 10 * _SECOND_NS},
        {},
    ]
    # When: interval_thread_use reads the training session record and trace.
    interval = require_object(interval_thread_use(exchanges, record, _AFFINITY), "thread use")
    # Then: threads used and page faults per pass succeed for N > 4096.
    assert interval["threads_used"] == "2.97"
    assert interval["page_faults_per_pass"] == {"minor": "1", "major": "0"}


def test_should_validate_large_forward_count_when_sample_output_loss_exceeds_4096(
    measured_bundle: Path,
) -> None:
    # Given: a scored forward report whose time-budget prefix exceeds 4096 forwards.
    raw = _session_raw(measured_bundle, "scored")
    metadata = require_object(raw["forward_session"], "forward session")
    sample = require_object(
        require_object(require_array(metadata["intervals"], "intervals")[0], "iv")["sample"],
        "sample",
    )
    loss = require_object(sample["sample_output_loss"], "sample_output_loss")
    loss["forward_count"] = 581_631
    loss["final_ordinal"] = 581_630
    report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }
    # When: the public schema validates the report envelope.
    # Then: counts up to the protocol safety bound pass, and exceeding it fails closed.
    validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    loss["forward_count"] = 2_147_483_648
    loss["final_ordinal"] = 2_147_483_647
    over_report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
    over_envelope: JsonObject = {**envelope, "data": measurement_campaign([over_report])}
    with pytest.raises(BenchmarkError, match="validation failed"):
        validate_public_document(_ROOT, "command-envelope.schema.json", over_envelope)
