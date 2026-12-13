"""Synthetic causal-clock controls, not measured engine performance or acceptance."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest
from forward_session.time_budget.test_time_budget_report import _raw as session_raw
from kamerton_benchmark.adaptive.adaptive_parameters import MAXIMUM_EVIDENCE_FILES
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.publication.comparison_cost import _aggregate
from kamerton_benchmark.publication.wall_cost import (
    PointWallObserver,
    _partition,
    cost_path,
    disclose_point_cost,
)
from kamerton_benchmark.publication.wall_observation import (
    ORDINARY_BASIS,
    SESSION_LOAD_BASIS,
    SESSION_PREPARATION_BASIS,
    observe_wall,
    verify_session_load,
    verify_session_load_sample,
    wall_interval,
)
from kamerton_benchmark.publication.wall_observation import (
    SESSION_BASIS as WALL_SESSION_BASIS,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.tuning.tuning_plan import invocation_context
from tuning.test_tuning_comparison_integration import tuning_configuration

_MEMORY_SAMPLE_ORDINAL = 1
_POINT_WALL_NS = 100
_SCORED_NS = 0
_OVERHEAD_NS = 80
_COMPARISON_WALL_NS = 300
# Contract: the hard per-point file cap, so the shared session settings' own limit never binds.
_HARD_FILE_LIMIT = MAXIMUM_EVIDENCE_FILES
# raw.json and report.json inside the bundle, plus the sibling cost receipt counted against it.
_SESSION_FILES_WITH_RECEIPT = 3


def _phases() -> list[JsonValue]:
    return [
        {"category": category, "started_ns": started, "completed_ns": completed}
        for category, started, completed in (
            ("initialization", 100, 110),
            ("fitness", 110, 120),
            ("ready", 120, 130),
            ("collection", 130, 180),
            ("finish", 180, 200),
        )
    ]


@pytest.fixture
def synthetic_point(tmp_path: Path) -> Iterator[tuple[FileStore, Path, JsonObject]]:
    store = FileStore(tmp_path)
    bundle = store.create_directory(Path("results/result-synthetic"))
    samples = []
    for ordinal, (started, completed) in enumerate(((145, 155), (160, 170))):
        identity = "sample-" + str(ordinal) * 64
        directory = store.create_directory(bundle.relative_to(store.root) / "samples" / identity)
        duration = None if ordinal == _MEMORY_SAMPLE_ORDINAL else completed - started
        sample: JsonObject = {"sample_id": identity, "duration_ns": duration}
        response: JsonObject = {
            "duration_ns": duration,
            "wall_observation": observe_wall(started, completed, ORDINARY_BASIS),
        }
        store.create_once_json(directory / "worker-response.json", response)
        samples.append(sample)
    context = invocation_context(
        {"tuning": {**tuning_configuration(), "one_step_check": True}},
        ("pilot", 0, "baseline"),
        999,
        0,
    )
    raw: JsonObject = {
        "result_identity": "TEST_ONLY_SYNTHETIC",
        "report_kind": "benchmark",
        "measurement_parameters": {},
        "warmup": [],
        "pairs": [],
        "correctness_samples": [],
        "ipc_diagnostics": [{}],
        "tuning": {
            "context": context,
            "sample": samples[0],
            "before": {},
            "after": {},
            "one_step_identity": {},
        },
        "memory_run": {"status": "succeeded", "sample": samples[1]},
    }
    store.create_once_json(bundle / "raw.json", raw)
    store.create_once_json(bundle / "report.json", {"TEST_ONLY_SYNTHETIC": True})
    observer = PointWallObserver(enabled=False)
    observer.started, observer.completed, observer.phases = 100, 200, _phases()
    observer.retain(store, bundle, raw)
    yield store, bundle, raw
    store.close()


def _session_bundle(store: FileStore, *, evidence_file_limit: int) -> tuple[Path, JsonObject]:
    """A synthetic forward-session point whose receipt the production observer retains."""
    bundle = store.create_directory(Path("results/result-session"))
    raw = session_raw()
    raw["result_identity"] = "TEST_ONLY_SYNTHETIC"
    parameters = require_object(raw["measurement_parameters"], "parameters")
    budget = require_object(parameters["session_time_budget"], "time budget")
    budget["evidence_file_limit"] = evidence_file_limit
    store.create_once_json(bundle / "raw.json", raw)
    store.create_once_json(bundle / "report.json", {"TEST_ONLY_SYNTHETIC": True})
    observer = PointWallObserver(enabled=False)
    observer.started, observer.completed, observer.phases = 100, 200, _phases()
    observer.retain(store, bundle, raw)
    return bundle, raw


@pytest.fixture
def session_point(tmp_path: Path) -> Iterator[tuple[Path, JsonObject]]:
    store = FileStore(tmp_path)
    yield _session_bundle(store, evidence_file_limit=_HARD_FILE_LIMIT)
    store.close()


def _rewrite_receipt(bundle: Path, fault: str) -> None:
    """Replace the retained receipt with one adjacent fault, as a damaged or swapped file would."""
    path = cost_path(bundle)
    if fault == "corrupt-bytes":
        path.write_bytes(path.read_bytes()[:-1])
        return
    record = load_json(path, "point cost receipt", canonical=True)
    if fault == "other-binding":
        require_object(record["binding"], "binding")["raw_sha256"] = "0" * 64
    else:
        phases = require_array(record["phases"], "phases")
        phases[1], phases[2] = phases[2], phases[1]
    path.write_bytes(canonical_json_bytes(record))


def test_should_record_breakdown_not_measured_when_a_session_point_has_no_sample_roles(
    session_point: tuple[Path, JsonObject],
) -> None:
    # Given: a session point; its sessions are neither warmup, pair nor memory samples.
    bundle, _raw = session_point
    # When: the retained receipt is read back.
    receipt = load_json(cost_path(bundle), "point cost receipt", canonical=True)
    # Then: its breakdown names the session method instead of counting RUNs as unattributed.
    breakdown = require_object(receipt["breakdown"], "breakdown")
    assert breakdown["status"] == "not_measured"
    assert SESSION_BASIS in str(breakdown["reason"])
    assert receipt["sample_intervals"] == []


def test_should_disclose_breakdown_not_applicable_when_a_session_point_is_assessed(
    session_point: tuple[Path, JsonObject],
) -> None:
    # Given: a session point with a retained cost receipt.
    bundle, raw = session_point
    # When: the publication disclosure reads it.
    disclosure = disclose_point_cost(bundle, raw)
    # Then: the pair/adaptive/tuning sample-role breakdown is explicitly not applicable.
    assert disclosure == {
        "status": "not_applicable",
        "reason": "point_cost_sample_roles_do_not_classify_session_intervals",
        "measurement_basis": SESSION_BASIS,
    }


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        pytest.param("corrupt-bytes", "BENCH_JSON_INVALID", id="corrupt-bytes"),
        pytest.param("other-binding", "BENCH_WALL_CHRONOLOGY", id="other-result-binding"),
        pytest.param("unsorted-phases", "BENCH_WALL_CHRONOLOGY", id="unsorted-phases"),
    ],
)
def test_should_refuse_session_cost_receipt_when_it_is_damaged_or_bound_elsewhere(
    session_point: tuple[Path, JsonObject], fault: str, code: str
) -> None:
    # Given: a session point whose retained cost receipt carries one adjacent fault.
    bundle, raw = session_point
    _rewrite_receipt(bundle, fault)
    # When: the publication disclosure reads it.
    with pytest.raises(BenchmarkError) as failure:
        disclose_point_cost(bundle, raw)
    # Then: the session method does not excuse the receipt from the checks every bundle passes.
    assert failure.value.code == code


def test_should_refuse_session_cost_receipt_when_the_bundle_exceeds_its_declared_file_limit(
    tmp_path: Path,
) -> None:
    # Given: a session point at its declared file limit with its cost receipt, then one file more.
    with closing(FileStore(tmp_path)) as store:
        bundle, raw = _session_bundle(store, evidence_file_limit=_SESSION_FILES_WITH_RECEIPT)
        store.create_once_json(bundle / "TEST_ONLY-extra.json", {"TEST_ONLY_SYNTHETIC": True})
        # When: the publication disclosure reads the receipt.
        with pytest.raises(BenchmarkError) as failure:
            disclose_point_cost(bundle, raw)
    # Then: the plan's own session evidence limit binds, not only the unchanged hard caps.
    assert failure.value.code == "BENCH_ARTIFACT_BUDGET"


def test_should_partition_actual_anchor_roles_when_an_untimed_memory_duration_stays_null(
    synthetic_point: tuple[FileStore, Path, JsonObject],
) -> None:
    # Given: explicitly synthetic clock anchors, with a separately untimed memory run.
    _store, bundle, raw = synthetic_point
    before = (bundle / "raw.json").read_bytes()
    # When: the same production cost reader replays the sidecar against source-bound bytes.
    disclosure = disclose_point_cost(bundle, raw)
    # Then: design time is excluded from overhead, never relabelled as a scored sample.
    assert disclosure["total_ns"] == _POINT_WALL_NS
    assert disclosure["scored_work_ns"] == _SCORED_NS
    assert disclosure["design_unscored_ns"] == {
        "calibration": 0,
        "pilot": 10,
        "memory": 10,
        "warmup": 0,
    }
    assert disclosure["overhead_ns"] == _OVERHEAD_NS
    assert disclosure["target_status"] == "analysis_required"
    assert disclosure["target_is_eligibility_gate"] is False
    assert (
        require_object(require_object(raw["memory_run"], "run")["sample"], "sample")["duration_ns"]
        is None
    )
    assert (bundle / "raw.json").read_bytes() == before
    assert cost_path(bundle).parent == bundle.parent and not cost_path(bundle).is_relative_to(
        bundle
    )


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("gap", id="phase-gap"),
        pytest.param("missing", id="missing-phase"),
        pytest.param("overlap", id="overlapping-invocations"),
        pytest.param("outside", id="invocation-outside-collection"),
    ],
)
def test_should_refuse_incomplete_chronology_when_partitions_would_hide_time(fault: str) -> None:
    # Given: one adjacent fault in a fully synthetic causal partition.
    phases = _phases()
    interval: JsonObject = {"started_ns": 140, "completed_ns": 150, "category": "scored"}
    intervals: list[JsonValue] = [interval]
    if fault == "gap":
        require_object(phases[1], "phase")["started_ns"] = 111
    elif fault == "missing":
        phases.pop(1)
    elif fault == "overlap":
        intervals.append(dict(interval))
    else:
        interval.update(started_ns=110, completed_ns=120)
    # When: the production accounting guard evaluates it.
    # Then: neither missing design phases, overlaps nor controller time becomes a speed.
    with pytest.raises(BenchmarkError):
        _partition(100, 200, phases, intervals)


def test_should_keep_cost_missing_when_a_standalone_result_has_no_separate_receipt(
    tmp_path: Path,
) -> None:
    # Given: no cost receipt is available; no numerical result is being admitted here.
    # When: the read-only cost disclosure is requested.
    result = disclose_point_cost(tmp_path / "result", {})
    # Then: absence is explicit, not an overhead zero or a reconstructed time.
    assert result["status"] == "not_measured" and "total_ns" not in result


def test_should_aggregate_all_point_costs_when_comparison_work_is_sequential() -> None:
    # Given: two synthetic observed point ranges inside one comparison range.
    point = _partition(100, 200, _phases(), [])
    records: list[JsonObject] = [
        {"started_ns": 100, "completed_ns": 200, "breakdown": point},
        {"started_ns": 220, "completed_ns": 320, "breakdown": copy.deepcopy(point)},
    ]
    # When: outer queue/verification gaps are accounted as unattributed overhead.
    result = _aggregate(50, 350, records)
    # Then: every point and the full outer gap are retained, and overlap cannot double count.
    assert result["total_ns"] == result["overhead_ns"] == _COMPARISON_WALL_NS
    records[1]["started_ns"] = 150
    with pytest.raises(BenchmarkError):
        _aggregate(50, 350, records)


def test_should_refuse_changed_wall_duration_when_clock_anchors_do_not_match() -> None:
    # Given: exact synthetic existing-boundary anchors.
    record = observe_wall(10, 20, ORDINARY_BASIS)
    # When: either their derived duration or a purported measured duration differs.
    # Then: the observer cannot silently replace or repair timing evidence.
    with pytest.raises(BenchmarkError):
        wall_interval(record, 9)
    record["duration_ns"] = 11
    with pytest.raises(BenchmarkError):
        wall_interval(record)


def test_should_refuse_ready_exchange_when_load_wall_observation_is_deleted() -> None:
    # Given: a complete READY exchange with preparation, load, and OPEN wall intervals, then one
    # planted deletion removing load_wall_observation.
    ready: JsonObject = {
        "preparation_wall_observation": observe_wall(10, 100, SESSION_PREPARATION_BASIS),
        "load_wall_observation": observe_wall(20, 100, SESSION_LOAD_BASIS),
        "wall_observation": observe_wall(30, 100, WALL_SESSION_BASIS),
        "duration_ns": 70,
    }
    sample: JsonObject = {"load_to_ready": copy.deepcopy(ready["load_wall_observation"])}
    verify_session_load(ready)
    verify_session_load_sample(ready, sample, copy.deepcopy(sample))
    del ready["load_wall_observation"]
    # When: replaying the READY record alone or with matching empty sample/response records.
    with pytest.raises(BenchmarkError, match="load observation differs or is missing") as direct:
        verify_session_load(ready)
    with pytest.raises(BenchmarkError, match="load observation differs or is missing") as paired:
        verify_session_load_sample(ready, {}, {})
    # Then: both paths refuse fail-closed with BENCH_SESSION_REPLAY.
    assert direct.value.code == "BENCH_SESSION_REPLAY"
    assert paired.value.code == "BENCH_SESSION_REPLAY"
