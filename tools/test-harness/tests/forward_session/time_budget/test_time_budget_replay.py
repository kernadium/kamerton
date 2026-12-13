"""Replay of retained pilot session traces built with the harness's own state machine.

The retained bytes are synthetic (no engine, no timing evidence); the command frames come from
the real SessionState, so replay sees exactly what the worker would have retained.
"""

import copy
import os
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS as METHOD_BASIS
from kamerton_benchmark.forward_session.time_budget import (
    CORRECTNESS_TIMING_SCOPE,
    TIME_BUDGET_POLICY,
    Exchange,
    TimeBudget,
)
from kamerton_benchmark.forward_session.time_budget_session import (
    SessionLimits,
    policy_step,
    session_plan,
    verify_time_budget_trace,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_benchmark.measurement import measurement_replay
from kamerton_benchmark.models import WORKER_RESPONSE_SCHEMA
from kamerton_benchmark.ordinary.ordinary_session import (
    SessionState,
    encode_frame,
    fresh_session_id,
    open_body,
)
from kamerton_benchmark.publication.wall_observation import (
    SESSION_BASIS,
    SESSION_LOAD_BASIS,
    SESSION_PREPARATION_BASIS,
    observe_wall,
)
from kamerton_benchmark.results.report import derived_request_id, derived_sample_id
from kamerton_benchmark.runtime.source_binding import SOURCE_BINDING_ARTIFACT_PATH
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.supervision.session_evidence import (
    ExchangeBytes,
    SessionEvidenceWriter,
    stderr_reference,
)

from ..support import time_budget_parameters
from ..test_sample_identity import _SCOPE

_MILLISECOND = 1_000_000
_START = 10**12
_SOURCE: JsonObject = {"source_tree": "17" * 20}
_COMPLETION: JsonObject = {"status": "succeeded", "exit_code": 0}
_MEASURED_WORK = 1000


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            (CORRECTNESS_TIMING_SCOPE, None, False, "TEST_ONLY_AFTER_MODE"),
            id="admitted-correctness-scope",
        ),
        pytest.param(
            ("untimed_functional_protocol_smoke", None, False, "BENCH_MEAS_MODE"),
            id="admitted-status-refuses-wrong-scope",
        ),
        pytest.param(
            (CORRECTNESS_TIMING_SCOPE, 1, False, "BENCH_MEAS_MODE"),
            id="actual-clock",
        ),
        pytest.param(
            (
                "untimed_functional_protocol_smoke",
                None,
                True,
                "TEST_ONLY_AFTER_MODE",
            ),
            id="ordinary-memory-admits-functional-scope",
        ),
        pytest.param(
            (CORRECTNESS_TIMING_SCOPE, None, True, "BENCH_MEAS_MODE"),
            id="ordinary-memory-refuses-session-scope",
        ),
    ],
)
def test_should_select_exact_correctness_scope_when_generic_sample_replay_reads_worker_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, int | None, bool, str],
) -> None:
    # Given: Real generic identity and canonical worker-response IO; unrelated custody is stubbed.
    scope, duration, supplemental, expected_code = case
    raw: JsonObject = {
        **_SCOPE,
        "binding": {},
        "measurement_parameters": time_budget_parameters(),
        "report_kind": "benchmark" if supplemental else "correctness",
        "forward_session": {"policy": TIME_BUDGET_POLICY},
    }
    position: JsonObject = {"stage": "correctness", "ordinal": 0}
    sample_id = derived_sample_id(raw, position)
    directory = tmp_path / "samples" / sample_id
    directory.mkdir(parents=True)
    sample: JsonObject = {
        **position,
        "sample_id": sample_id,
        "request_id": derived_request_id(raw, sample_id),
        "step_count": 2,
        "duration_ns": duration,
        "timing_scope": scope,
    }
    (directory / "worker-response.json").write_bytes(
        canonical_json_bytes(
            {
                "status": "succeeded",
                "exit_code": 0,
                "duration_ns": duration,
                "timing_scope": scope,
                "stdout": {},
                "stderr": {},
                "descendant_cleanup_status": "linux_subreaper_procfs_no_survivor_observed",
            }
        )
    )
    monkeypatch.setattr(measurement_replay, "require_bound_observations", lambda *_args: None)
    monkeypatch.setattr(measurement_replay, "verify_time_budget_sample", lambda *_args: None)

    def after_mode(*_arguments: object) -> None:
        raise BenchmarkError(
            "TEST_ONLY_AFTER_MODE", "generic mode accepted; artifact checks follow"
        )

    monkeypatch.setattr(measurement_replay, "verify_stream_record", after_mode)
    context = measurement_replay.ReplayContext(tmp_path, raw, {}, {}, {}, set())
    # When: The ordinary generic replay entry reads the response, not the session-only reader.
    with pytest.raises(BenchmarkError) as caught:
        measurement_replay._verify_sample(context, sample, position, 2, untimed=supplemental)
    # Then: Valid labels reach later custody; wrong status, wrong scope and any clock refuse first.
    assert caught.value.code == expected_code


class _Trace:
    """Writes exchanges the way the worker retains them, driven by the real SessionState and the
    worker's own evidence writer."""

    def __init__(self, directory: Path, allowance: int, stderr: bytes = b"") -> None:
        self.directory = directory
        self.stderr = stderr
        self._directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        self.writer = SessionEvidenceWriter(self._directory_fd)
        request = canonical_json_bytes({"verb": "forward", "request_id": "request-synthetic"})
        (directory / "request.json").write_bytes(request)
        self.state = SessionState.for_request(
            request, fresh_session_id(), _SOURCE, allowance, positive_prefix=True
        )
        self.clock = _START
        self.records: list[JsonValue] = []
        ready: JsonObject = {
            "kind": "ready",
            "sequence": 0,
            "session_id": self.state.session_id,
            "initial_request_sha256": sha256_bytes(request),
            "source_binding": _SOURCE,
            "session_work_limit": allowance,
        }
        body = open_body(request, self.state.session_id, allowance)
        self.state.accept_ready(ready)
        record = self._record(0, ready, 5 * _MILLISECOND)
        record["load_wall_observation"] = observe_wall(
            _START - _MILLISECOND, self.clock, SESSION_LOAD_BASIS
        )
        record["preparation_wall_observation"] = observe_wall(
            _START - 2 * _MILLISECOND, self.clock, SESSION_PREPARATION_BASIS
        )
        self._retain(encode_frame(body), ready, record)

    def _record(self, sequence: int, acknowledgement: JsonObject, duration: int) -> JsonObject:
        started = self.clock + 1000
        self.clock = started + duration
        record: JsonObject = {
            "schema": WORKER_RESPONSE_SCHEMA,
            "kind": "session_ack",
            "acknowledgement": acknowledgement,
            "duration_ns": duration,
            "wall_observation": observe_wall(started, self.clock, SESSION_BASIS),
            "session_binding": {
                "session_id": self.state.session_id,
                "initial_request_sha256": self.state.request_sha256,
                **({"source_binding": _SOURCE} if sequence == 0 else {}),
            },
            "stderr": stderr_reference(self.stderr),
            "completed_total_work": self.state.completed_work,
            "utilization": None,
            "descendant_cleanup_status": None,
        }
        self.records.append(record)
        return record

    def _retain(self, sent: bytes, acknowledgement: JsonObject, record: JsonObject) -> None:
        received = encode_frame(canonical_json_bytes(acknowledgement))
        self.writer.append(ExchangeBytes(sent, received, self.stderr), record)

    def command(
        self, kind: str, count: int | None, duration: int, extra: JsonObject | None = None
    ) -> None:
        sent = self.state.command(kind, count)
        sequence = self.state.sequence
        identity: JsonObject = {"sequence": sequence, "session_id": self.state.session_id}
        if kind == "empty":
            acknowledgement: JsonObject = {"kind": "empty", **identity}
        elif kind == "run":
            acknowledgement = {
                "kind": "completed",
                **identity,
                "completed_work": count,
                "completed_total_work": self.state.attempted_work,
            }
        else:
            acknowledgement = {
                "kind": "finished",
                **identity,
                "completed_total_work": self.state.completed_work,
                "report": {
                    "name": "report",
                    "contract_id": "kamerton:engine_protocol:1.0",
                    "media_type": "application/json",
                    "path": "outputs/report.json",
                    "byte_count": "2",
                    "sha256": "a" * 64,
                },
            }
        self.state.acknowledge(acknowledgement)
        record = self._record(sequence, acknowledgement, duration)
        record.update(extra or {})
        self._retain(sent, acknowledgement, record)
        if kind == "finish":
            record["ordinary_completion"] = _COMPLETION

    def close(self) -> None:
        """Seal the evidence as the worker does when its session ends."""
        self.writer.close()
        os.close(self._directory_fd)


def _scored_trace(
    directory: Path,
    warm_ns: list[int],
    ending_ns: tuple[int, int] = (1_000 * _MILLISECOND, 1),
    measured: JsonObject | None = None,
    *,
    schedule_and_prior: tuple[int, int] | tuple[int, int, int] = (1, 0),
) -> JsonObject:
    """A scored session that follows its policy exactly, then FINISHes.

    The ending is the measured RUN's and FINISH's durations; `measured` adds worker fields to the
    measured RUN's record before it is retained. Every exchange retains the same stderr bytes.
    """
    measured_intervals, prior_scored_run_ns, *extra_work = schedule_and_prior
    measured_work = extra_work[0] if extra_work else _MEASURED_WORK
    measured_ns, finish_ns = ending_ns
    allowance = max(100_000, measured_work * measured_intervals + 10_000)
    parameters = time_budget_parameters()
    invocation: JsonObject = {
        "kind": METHOD_BASIS,
        "policy": TIME_BUDGET_POLICY,
        "stage": "score",
        "ordinal": 0,
        "source": _SOURCE,
        "session_work_limit": allowance,
        "warm_round_work_count": 100,
        "measured_work_count": measured_work,
        "measured_interval_count": measured_intervals,
        "point_started_ns": _START - 2 * _MILLISECOND,
        "prior_scored_run_ns": prior_scored_run_ns,
        "evidence_reserve": {"file_count": 0, "byte_count": 0},
    }
    source_path = directory / SOURCE_BINDING_ARTIFACT_PATH
    source_path.write_bytes(canonical_json_bytes(_SOURCE))
    trace = _Trace(directory, allowance, b"TEST_ONLY_STDERR\n")
    limits = SessionLimits(allowance, prior_scored_run_ns=prior_scored_run_ns)
    trace.command("empty", None, _MILLISECOND)
    plan = session_plan(invocation, TimeBudget.from_parameters(parameters))
    history: list[Exchange] = []
    durations = iter(warm_ns)
    while not isinstance(step := policy_step(plan, history, limits), str):
        duration = measured_ns if step[0] == "measured" else next(durations)
        trace.command("run", step[1], duration, measured if step[0] == "measured" else None)
        history.append(Exchange(step[0], step[1], duration))
    trace.command("finish", None, finish_ns)
    trace.close()
    (directory / "session-completion.json").write_bytes(canonical_json_bytes(_COMPLETION))
    return {
        "context": invocation,
        "exchanges": trace.records,
        "source_binding_reference": file_record(directory, source_path),
        "stop": step,
        "evidence_forced_measured": None,
    }


def test_should_rebuild_the_session_record_when_a_retained_trace_followed_its_policy(
    tmp_path: Path,
) -> None:
    # Given: A scored session whose rounds settle after a slow first round.
    document = _scored_trace(tmp_path, [400 * _MILLISECOND] + [300 * _MILLISECOND] * 30)
    before = {path: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    # When: The trace is replayed from its retained bytes.
    record = verify_time_budget_trace(tmp_path, document, time_budget_parameters())
    # Then: The policy's own stop, the measured RUN and the derived facts are rebuilt.
    assert record["stop"] == "policy_complete" and record["warm_end"] == "stable"
    assert record["measured_work_count"] == _MEASURED_WORK
    assert "procedure_status" not in record
    assert record["measured_duration_ns"] == 1_000 * _MILLISECOND
    slowdown = record["warm_slowdown"]
    assert isinstance(slowdown, dict) and slowdown["flagged"] is False
    assert record["time_to_full_speed_ns"] is not None
    assert all(path.read_bytes() == payload for path, payload in before.items())


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("stop", id="stop-reason-differs"),
        pytest.param("forced", id="unrecorded-forced-measurement"),
        pytest.param("allowance", id="declared-allowance-differs"),
    ],
)
def test_should_refuse_a_retained_trace_when_its_record_differs_from_the_policy(
    tmp_path: Path, mutation: str
) -> None:
    # Given: A valid retained trace with one recorded fact changed.
    document = _scored_trace(tmp_path, [300 * _MILLISECOND] * 30)
    changed = copy.deepcopy(document)
    context = changed["context"]
    assert isinstance(context, dict)
    if mutation == "stop":
        changed["stop"] = "work_allowance"
    elif mutation == "forced":
        changed["evidence_forced_measured"] = 0
    else:
        context["session_work_limit"] = 99_999
    # When: the trace is replayed.
    # Then: replay refuses it.
    with pytest.raises(BenchmarkError):
        verify_time_budget_trace(tmp_path, changed, time_budget_parameters())


_CROSSING_NS = 605 * 1_000_000_000


def test_should_stop_before_next_interval_when_earlier_interval_crosses_scored_run_budget(
    tmp_path: Path,
) -> None:
    # Given: A 3-interval scored start whose first measured interval crosses the 600 s cap.
    document = _scored_trace(
        tmp_path,
        [300 * _MILLISECOND] * 30,
        (_CROSSING_NS, 1),
        schedule_and_prior=(3, 0),
    )
    # When: The trace is replayed.
    record = verify_time_budget_trace(tmp_path, document, time_budget_parameters())
    # Then: The first interval is kept and the session halts with scored_run_budget_seconds.
    assert record["stop"] == "scored_run_budget_seconds"
    assert record["measured_intervals_ns"] == [_CROSSING_NS]
    assert record["over_time_budget"] == "scored_run_budget_seconds"


def test_should_complete_cleanly_when_final_interval_crosses_scored_run_budget(
    tmp_path: Path,
) -> None:
    # Given: A 1-interval scored start whose final interval crosses the 600 s soft cap.
    document = _scored_trace(
        tmp_path,
        [300 * _MILLISECOND] * 30,
        (_CROSSING_NS, 1),
        schedule_and_prior=(1, 0),
    )
    # When: The trace is replayed.
    record = verify_time_budget_trace(tmp_path, document, time_budget_parameters())
    # Then: Completing the final planned interval finishes policy_complete with no overrun.
    assert record["stop"] == "policy_complete"
    assert record["measured_intervals_ns"] == [_CROSSING_NS]
    assert record["over_time_budget"] is None
