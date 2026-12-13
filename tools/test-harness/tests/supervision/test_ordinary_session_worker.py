"""Real worker/pipe/completion controls using synthetic ordinary receipts, no native engine."""

import copy
import json
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.publication.wall_observation import (
    SESSION_BASIS,
    SESSION_LOAD_BASIS,
    SESSION_PREPARATION_BASIS,
    observe_wall,
    verify_session_load_sample,
    wall_interval,
)
from kamerton_benchmark.supervision.session_evidence import read_session_evidence
from ordinary_session_test_support import session_fixture

_DELAY_FLOOR_NS = 120_000_000
_LARGE_STDERR_BYTES = 256 << 10
_NONFINITE_EXIT = 3


@pytest.fixture
def load_ready() -> JsonObject:
    """Authored clock anchors, not a process launch or performance observation."""
    return {
        "preparation_wall_observation": observe_wall(10, 100, SESSION_PREPARATION_BASIS),
        "load_wall_observation": observe_wall(20, 100, SESSION_LOAD_BASIS),
        "wall_observation": observe_wall(30, 100, SESSION_BASIS),
        "duration_ns": 70,
    }


@pytest.mark.parametrize(
    "part,observation",
    [
        ("load_wall_observation", observe_wall(20, 100, SESSION_BASIS)),
        ("load_wall_observation", {**observe_wall(20, 100, SESSION_LOAD_BASIS), "clock": "engine"}),
        ("load_wall_observation", {**observe_wall(20, 100, SESSION_LOAD_BASIS), "duration_ns": 79}),
        ("load_wall_observation", observe_wall(-1, 100, SESSION_LOAD_BASIS)),
        ("load_wall_observation", observe_wall(9, 100, SESSION_LOAD_BASIS)),
        ("load_wall_observation", observe_wall(31, 100, SESSION_LOAD_BASIS)),
        ("load_wall_observation", observe_wall(20, 101, SESSION_LOAD_BASIS)),
        ("load_wall_observation", None),
        ("preparation_wall_observation", observe_wall(10, 101, SESSION_PREPARATION_BASIS)),
        ("preparation_wall_observation", None),
        ("wall_observation", observe_wall(30, 99, SESSION_BASIS)),
        ("wall_observation", observe_wall(30, 100, SESSION_LOAD_BASIS)),
    ],
    ids=[
        "wrong-basis",
        "engine-clock",
        "wrong-duration",
        "negative-start",
        "before-preparation",
        "after-open",
        "changed-ready-end",
        "null-load",
        "changed-preparation-end",
        "missing-preparation",
        "changed-open-end",
        "wrong-open-basis",
    ],
)
def test_should_reject_changed_load_clock_boundaries_when_ready_is_replayed(
    load_ready: JsonObject, part: str, observation: JsonObject | None
) -> None:
    # Given: internally consistent authored preparation, launch, OPEN and READY anchors.
    load_ready[part] = observation
    sample = {"load_to_ready": load_ready["load_wall_observation"]}
    # When: one retained interval is malformed or violates the declared launch boundary.
    # Then: even an exactly matching sample cannot make that observation valid.
    with pytest.raises(BenchmarkError):
        verify_session_load_sample(load_ready, sample, sample)


@pytest.mark.parametrize(
    "target",
    ["ready", "sample", "response", "changed_sample", "changed_response"],
    ids=[
        "ready-missing",
        "sample-missing",
        "response-missing",
        "sample-differs",
        "response-differs",
    ],
)
def test_should_reject_one_sided_load_observation_when_sample_custody_is_checked(
    load_ready: JsonObject, target: str
) -> None:
    # Given: three independently retained copies of the same harness observation.
    sample = {"load_to_ready": copy.deepcopy(load_ready["load_wall_observation"])}
    response = copy.deepcopy(sample)
    # When: one copy is removed or replaced without changing the other retained records.
    if target == "ready":
        del load_ready["load_wall_observation"]
    elif target == "sample":
        del sample["load_to_ready"]
    elif target == "response":
        del response["load_to_ready"]
    else:
        owner = sample if target == "changed_sample" else response
        owner["load_to_ready"] = observe_wall(21, 100, SESSION_LOAD_BASIS)
    # Then: partial or differing evidence refuses rather than becoming historical missing data.
    with pytest.raises(BenchmarkError, match="load observation differs or is missing"):
        verify_session_load_sample(load_ready, sample, response)


def test_should_refuse_missing_load_when_ready_lacks_load_observation(
    load_ready: JsonObject,
) -> None:
    # Given: a READY record missing its launch load observation.
    del load_ready["load_wall_observation"]
    # When: load observation custody is verified.
    # Then: replay refuses instead of treating a missing launch timestamp as optional.
    with pytest.raises(BenchmarkError, match="load observation differs or is missing"):
        verify_session_load_sample(load_ready, {}, {})


def test_should_finish_exact_state_when_empty_and_work_are_acknowledged(
    tmp_path: Path,
) -> None:
    # Given: a fake native process using existing ordinary output/generation receipts.
    with session_fixture(tmp_path, "good") as (worker, declaration, directory):
        with worker.ordinary_session(declaration) as session:
            preparation = require_object(
                session.ready["preparation_wall_observation"], "preparation"
            )
            preparation_start, preparation_end = wall_interval(preparation)
            load = require_object(session.ready["load_wall_observation"], "load")
            launch_start, load_end = wall_interval(load)
            open_start, open_end = wall_interval(session.ready["wall_observation"])
            assert preparation["basis"] == SESSION_PREPARATION_BASIS
            assert load["basis"] == SESSION_LOAD_BASIS
            assert (
                preparation_start
                <= launch_start
                <= open_start
                < open_end
                == load_end
                == preparation_end
            )
            retained = read_session_evidence(directory, sealed=False)[0].record
            assert retained["load_wall_observation"] == load
            empty = session.empty()
            assert "load_wall_observation" not in empty
            duration = empty["duration_ns"]
            assert isinstance(duration, int) and not isinstance(duration, bool)
            assert empty["completed_total_work"] == 0 and duration > 0
            session.run(1)
            # When: the first acknowledged work has not yet committed any final output.
            assert not (directory / "outputs/report.json").exists()
            session.run(1)
            terminal = session.finish()
            assert "load_wall_observation" not in terminal
        # Then: existing ordinary_train completion validates all2updates and final state.
        assert terminal["completed_total_work"] == declaration.work_limit
        report = json.loads((directory / "outputs/report.json").read_bytes())
        assert len(report["provenance"]["train_steps"]) == declaration.work_limit
        assert report["provenance"]["update_evidence"]["after"]["update_count"] == "2"
        assert (
            terminal["descendant_cleanup_status"] == "linux_subreaper_procfs_no_survivor_observed"
        )


def test_should_drain_more_than_a_pipe_buffer_of_library_stderr_before_ready_when_checked(
    tmp_path: Path,
) -> None:
    # Given: the fake engine redirects PROCESSstdout and emits256KiB before READY.
    with (
        session_fixture(tmp_path, "stderr") as (worker, declaration, _directory),
        worker.ordinary_session(declaration) as session,
    ):
        # When: concurrent drain permits actual READY rather than deadlocking.
        # Then: the assertion checks this exact declared outcome.
        assert (
            require_object(session.ready["stderr"], "session stderr")["byte_count"]
            == _LARGE_STDERR_BYTES
        )
        session.run(declaration.work_limit)
        session.finish()


def test_should_delay_completed_ack_until_the_slow_fake_device_step_finishes_when_checked(
    tmp_path: Path,
) -> None:
    # Given: a planted120ms completion delay, not an engine performance measurement.
    with (
        session_fixture(tmp_path, "slow") as (worker, declaration, _directory),
        worker.ordinary_session(declaration) as session,
    ):
        # When: the worker externally times send through the complete acknowledgement.
        response = session.run(declaration.work_limit)
        # Then: a queued wrapper cannot acknowledge before that completion delay.
        duration = response["duration_ns"]
        assert isinstance(duration, int) and not isinstance(duration, bool)
        assert duration >= _DELAY_FLOOR_NS
        session.finish()


def test_should_preserve_mid_session_nonfinite_exit_three_without_partial_state_when_checked(
    tmp_path: Path,
) -> None:
    # Given: one successful step then a planted nonfinite failure before the next acknowledgement.
    with session_fixture(tmp_path, "fail") as (worker, declaration, directory):
        session = worker.ordinary_session(declaration)
        session.run(1)
        # When: the process exits3 while a second request is outstanding.
        with pytest.raises(BenchmarkError):
            session.run(1)
        # Then: failure is terminal, actual exit3 is retained and no final state is published.
        last_response = session.last_response
        assert last_response is not None
        assert last_response["exit_code"] == _NONFINITE_EXIT
        assert last_response["completed_total_work"] == 1
        assert last_response["attempted_total_work"] == declaration.work_limit
        assert not (directory / "outputs/report.json").exists()
        assert not any((directory / "outputs").iterdir())
        failure = json.loads((directory / "session-terminal.json").read_bytes())
        assert failure["exit_code"] == _NONFINITE_EXIT and failure["status"] == "failed"


def test_should_reject_unframed_engine_stdout_instead_of_skipping_library_output_when_checked(
    tmp_path: Path,
) -> None:
    # Given: a deliberate violation of the sole public framing channel.
    with session_fixture(tmp_path, "unframed") as (worker, declaration, directory):
        # When: no resynchronization or fake READY is admitted.
        # Then: the assertion checks this exact declared outcome.
        with pytest.raises(BenchmarkError, match=r"unframed|oversized"):
            worker.ordinary_session(declaration)
        assert not (directory / "outputs/report.json").exists()
