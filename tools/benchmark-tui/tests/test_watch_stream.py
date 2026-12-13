"""Folding the recorded `watch --jsonl` stream into whole snapshots."""

from __future__ import annotations

import json

import pytest
from kamerton_benchmark_tui.machine_interface.events import WatchSnapshot, WatchSnapshotAssembler
from kamerton_benchmark_tui.machine_interface.fields import HarnessProtocolError
from recorded_harness import RECORDED_LOGICAL_CPUS, fixture_lines


def assemble(lines: list[str]) -> list[WatchSnapshot]:
    assembler = WatchSnapshotAssembler()
    snapshots = [assembler.feed(line) for line in lines]
    return [snapshot for snapshot in snapshots if snapshot is not None]


def test_should_report_the_running_attempt_when_a_runner_holds_the_lock() -> None:
    # Given:
    lines = fixture_lines("watch-running.jsonl")

    # When:
    snapshots = assemble(lines)

    # Then:
    assert len(snapshots) == 1
    running = snapshots[0].running
    assert len(running) == 1
    assert running[0].cell_id == "dotnet-educational-forward"
    assert running[0].runner_active
    assert running[0].execution_state == "running"


def test_should_report_interrupted_when_no_runner_holds_the_lock() -> None:
    # Given:
    lines = fixture_lines("watch-interrupted.jsonl")

    # When:
    running = assemble(lines)[0].running

    # Then:
    assert running[0].execution_state == "interrupted"
    assert not running[0].runner_active
    assert running[0].stop_requested


def test_should_yield_every_snapshot_once_when_following_a_whole_lifecycle() -> None:
    # Given:
    lines = fixture_lines("watch-follow-lifecycle.jsonl")

    # When:
    snapshots = assemble(lines)

    # Then:
    revisions = [snapshot.revision for snapshot in snapshots]
    assert revisions[0] == 0
    assert revisions == sorted(revisions)
    assert any(snapshot.running for snapshot in snapshots)
    final = snapshots[-1]
    assert sorted(attempt.disposition for attempt in final.finished) == ["cancelled", "failed"]
    assert final.readiness.logical_cpu_count == RECORDED_LOGICAL_CPUS


def test_should_refuse_the_stream_when_a_sequence_number_repeats() -> None:
    # Given:
    first_line = fixture_lines("watch-running.jsonl")[0]
    assembler = WatchSnapshotAssembler()
    assembler.feed(first_line)

    # When:
    with pytest.raises(HarnessProtocolError) as raised:
        assembler.feed(first_line)

    # Then:
    assert "sequence" in str(raised.value)


def test_should_refuse_an_event_when_no_snapshot_has_started() -> None:
    # Given:
    running_line = fixture_lines("watch-running.jsonl")[1]

    # When:
    with pytest.raises(HarnessProtocolError) as raised:
        WatchSnapshotAssembler().feed(running_line)

    # Then:
    assert "outside a snapshot" in str(raised.value)


def test_should_refuse_a_disposition_when_the_harness_never_defined_it() -> None:
    # Given: the recorded finished stream with one disposition mutated
    lines = fixture_lines("watch-finished.jsonl")
    event = json.loads(lines[1])
    event["disposition"] = "paused"
    lines[1] = json.dumps(event) + "\n"

    # When:
    with pytest.raises(HarnessProtocolError) as raised:
        assemble(lines)

    # Then:
    assert "'paused'" in str(raised.value)


def test_should_refuse_an_event_when_it_claims_to_be_authoritative() -> None:
    # Given:
    event = json.loads(fixture_lines("watch-running.jsonl")[0])
    event["authoritative"] = True

    # When:
    with pytest.raises(HarnessProtocolError) as raised:
        WatchSnapshotAssembler().feed(json.dumps(event))

    # Then:
    assert "authoritative" in str(raised.value)
