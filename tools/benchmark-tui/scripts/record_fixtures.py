"""Record the benchmark TUI's machine-interface fixtures from the real harness command line.

Run from the repository root; no benchmark executes and no device is touched:

    PYTHONPATH=tools/test-harness/src:canonical-reference/src taskset -c 16-31 \
        .venv/bin/python -B tools/benchmark-tui/scripts/record_fixtures.py

Every recorded fixture is the exact standard output of one real harness command, run against a
fresh state directory below build/benchmark/tui-fixtures/. One `watch --jsonl --follow` process
runs through the whole lifecycle, so its fixture is a real multi-snapshot stream. Running and
finished attempts are staged through the harness store's own transactions (begin_attempt,
claim_cell, runner_authority, fail_attempt): those are the calls its runner makes, and a real
run would execute an engine. The measurement report fixture is assembled with synthetic values
(see assembled_report.py) and validated against the published envelope schema, because a
current-format result bundle cannot be produced without a benchmark run.

This script reaches into harness internals only to stage state. The TUI itself never does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import jsonschema
from assembled_report import assemble_measurement_report
from kamerton_benchmark.jsonio import BenchmarkError, canonical_json_bytes
from kamerton_benchmark.results.execution import fail_attempt
from kamerton_benchmark.storage.store import FileStore
from recording_identity import recording_source_snapshot, schema_registry

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIRECTORY = REPOSITORY_ROOT / "tools/benchmark-tui/tests/fixtures"
STATE_PARENT = REPOSITORY_ROOT / "build/benchmark/tui-fixtures"
SCHEMA_DIRECTORY = REPOSITORY_ROOT / "benchmarks/schemas"
ENVELOPE_SCHEMA = SCHEMA_DIRECTORY / "command-envelope.schema.json"
EVENT_SCHEMA = SCHEMA_DIRECTORY / "event.schema.json"
PLAN_DIRECTORY = "tools/benchmark-tui/tests/plans"
EDUCATIONAL_PLAN = f"{PLAN_DIRECTORY}/dotnet-educational-forward.json"
OPTIMIZED_TRAIN_PLAN = f"{PLAN_DIRECTORY}/dotnet-optimized-ordinary-train.json"
OPTIMIZED_PLAN = f"{PLAN_DIRECTORY}/dotnet-optimized-forward.json"
FOLLOW_FIXTURE = "watch-follow-lifecycle.jsonl"
# derived: the harness watch loop polls once per second (POLL_INTERVAL_SECONDS = 1); waiting 1.5
# polls before each recorded state lets the follow stream emit it. Shorter waits may merge states.
FOLLOW_SETTLE_SECONDS = 1.5


def stage_plans() -> None:
    """Bind the test-only plans to the actual current decisions, in place; no benchmark runs.

    The fixture recorder previews and queues these plans. They use report_kind correctness
    and cannot launch a timed run.
    """

    for relative in (EDUCATIONAL_PLAN, OPTIMIZED_TRAIN_PLAN, OPTIMIZED_PLAN):
        path = REPOSITORY_ROOT / relative
        document = json.loads(path.read_text())
        document["decision_digests"] = {
            name: hashlib.sha256(
                (REPOSITORY_ROOT / f"spec/decisions/{name}.json").read_bytes()
            ).hexdigest()
            for name in document["decision_digests"]
        }
        path.write_bytes(canonical_json_bytes(document))


def manifest_entry(
    name: str, arguments: list[str], exit_status: int, output: bytes
) -> dict[str, object]:
    return {
        "arguments": arguments,
        "exit_status": exit_status,
        "file": name,
        "sha256": hashlib.sha256(output).hexdigest(),
    }


class FixtureRecorder:
    """Run harness commands against one fresh state root and keep their exact output."""

    def __init__(self, state_root: Path, actor: str) -> None:
        self.state_root = state_root
        self.actor = actor
        self.manifest: list[dict[str, object]] = []
        self.request_count = 0

    def command(self, arguments: list[str]) -> list[str]:
        location = ["--repository-root", str(REPOSITORY_ROOT), "--state-root", str(self.state_root)]
        return [sys.executable, "-B", "-m", "kamerton_benchmark", *arguments, *location]

    def invoke(self, arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            self.command(arguments), capture_output=True, check=False, cwd=REPOSITORY_ROOT
        )

    def record(self, name: str, arguments: list[str], *, expected_exit: int) -> bytes:
        completed = self.invoke(arguments)
        if completed.returncode != expected_exit or completed.stderr:
            message = completed.stderr.decode(errors="replace")
            raise SystemExit(f"{name}: exit {completed.returncode}, not {expected_exit}\n{message}")
        (FIXTURE_DIRECTORY / name).write_bytes(completed.stdout)
        entry = manifest_entry(name, arguments, completed.returncode, completed.stdout)
        self.manifest.append({**entry, "origin": "recorded_harness_stdout"})
        return completed.stdout

    def queue_revision(self) -> int:
        completed = self.invoke(["queue", "list", "--json"])
        return int(json.loads(completed.stdout)["data"]["revision"])

    def request_identity(self, operation: str) -> list[str]:
        self.request_count += 1
        identity = f"tui-fixture-{operation}-{self.request_count}"
        return ["--client-request-id", identity, "--actor", self.actor, "--json"]

    def control(
        self, name: str, operation: str, job_id: str | None, *, expected_exit: int = 0
    ) -> None:
        arguments = ["queue", operation]
        if job_id is not None:
            arguments += ["--job-id", job_id]
        arguments += ["--expected-revision", str(self.queue_revision())]
        self.record(name, arguments + self.request_identity(operation), expected_exit=expected_exit)

    def add(
        self, name: str, plan: str, *, revision: int | None = None, expected_exit: int = 0
    ) -> str:
        expected_revision = self.queue_revision() if revision is None else revision
        arguments = ["queue", "add", "--plan", plan, "--expected-revision", str(expected_revision)]
        output = self.record(
            name, arguments + self.request_identity("add"), expected_exit=expected_exit
        )
        envelope = json.loads(output)
        return str(envelope["data"]["job_id"]) if envelope["status"] == "success" else ""

    def snapshot(self, stem: str) -> None:
        time.sleep(FOLLOW_SETTLE_SECONDS)
        self.record(f"queue-list-{stem}.json", ["queue", "list", "--json"], expected_exit=0)
        self.record(f"watch-{stem}.jsonl", ["watch", "--jsonl"], expected_exit=0)


class FollowRecording:
    """One real `watch --jsonl --follow` process kept open across the whole lifecycle."""

    arguments = ("watch", "--jsonl", "--follow")

    def __init__(self, recorder: FixtureRecorder) -> None:
        self.recorder = recorder
        self.path = FIXTURE_DIRECTORY / FOLLOW_FIXTURE
        self.output = self.path.open("wb")
        self.started = time.monotonic()
        self.process = subprocess.Popen(
            recorder.command(list(self.arguments)), stdout=self.output, cwd=REPOSITORY_ROOT
        )

    def finish(self) -> None:
        time.sleep(FOLLOW_SETTLE_SECONDS)
        ticks = os.sysconf("SC_CLK_TCK")
        fields = Path(f"/proc/{self.process.pid}/stat").read_text().rsplit(")", 1)[1].split()
        cpu_seconds = (int(fields[11]) + int(fields[12])) / ticks
        wall_seconds = time.monotonic() - self.started
        self.process.send_signal(signal.SIGINT)
        exit_status = self.process.wait(timeout=30)
        self.output.close()
        output = self.path.read_bytes()
        entry = manifest_entry(FOLLOW_FIXTURE, list(self.arguments), exit_status, output)
        self.recorder.manifest.append({**entry, "origin": "recorded_harness_stdout"})
        print(f"watch --follow used {cpu_seconds:.2f} CPU s in {wall_seconds:.1f} wall s")


def record_plans(recorder: FixtureRecorder) -> None:
    for plan, name in (
        (EDUCATIONAL_PLAN, "plan-educational.json"),
        (OPTIMIZED_TRAIN_PLAN, "plan-optimized-train.json"),
    ):
        recorder.record(name, ["plan", "--plan", plan, "--json"], expected_exit=0)
    missing = ["plan", "--plan", "benchmarks/plans/missing.json", "--json"]
    recorder.record("error-plan-missing.json", missing, expected_exit=1)


def record_queueing(recorder: FixtureRecorder) -> tuple[str, str, str]:
    recorder.snapshot("empty")
    educational_job = recorder.add("queue-add-educational.json", EDUCATIONAL_PLAN)
    train_job = recorder.add("queue-add-optimized-train.json", OPTIMIZED_TRAIN_PLAN)
    recorder.add("error-stale-revision.json", OPTIMIZED_PLAN, revision=0, expected_exit=1)
    recorder.record(
        "error-stale-pause.json",
        ["queue", "pause", "--expected-revision", "0", *recorder.request_identity("pause")],
        expected_exit=1,
    )
    optimized_job = recorder.add("queue-add-optimized.json", OPTIMIZED_PLAN)
    recorder.snapshot("three-queued")
    recorder.control("queue-pause.json", "pause", None)
    recorder.snapshot("paused")
    recorder.control("queue-resume.json", "resume", None)
    recorder.control("error-cancel-not-running.json", "cancel", educational_job, expected_exit=1)
    return educational_job, train_job, optimized_job


def record_execution(recorder: FixtureRecorder, educational_job: str, optimized_job: str) -> None:
    """Run, stop and finish attempts through the store's runner transactions; nothing executes."""

    store = FileStore(recorder.state_root, actor=recorder.actor)
    try:
        educational_attempt = start_cell(
            recorder, store, educational_job, "dotnet-educational-forward"
        )
        with store.runner_authority():
            recorder.snapshot("running")
            recorder.control(
                "error-remove-running.json", "remove", educational_job, expected_exit=1
            )
            recorder.control("queue-cancel.json", "cancel", educational_job)
            recorder.snapshot("stop-requested")
        recorder.snapshot("interrupted")
        cancelled = BenchmarkError("BENCH_CANCELLED", "running attempt was cancelled")
        fail_attempt(store, educational_job, educational_attempt, cancelled, [])
        optimized_attempt = start_cell(recorder, store, optimized_job, "dotnet-optimized-forward")
        failed = BenchmarkError("BENCH_JOB_FAILED", "fixture failure staged by the recorder")
        fail_attempt(store, optimized_job, optimized_attempt, failed, [])
    finally:
        store.close()


def start_cell(recorder: FixtureRecorder, store: FileStore, job_id: str, cell_id: str) -> str:
    """Begin an attempt and claim its cell exactly as the runner does, without executing it."""

    attempt = store.begin_attempt(
        job_id,
        expected_revision=recorder.queue_revision(),
        client_request_id=f"tui-fixture-run-{job_id}",
        retry_abandoned=False,
    )
    store.claim_cell(
        job_id, cell_id, attempt, retry_abandoned=False, abandoned=lambda _attempt: False
    )
    return attempt


def record_lifecycle(recorder: FixtureRecorder) -> None:
    """Queue jobs through add, pause, run, stop and finish, recording each visible state."""

    follow = FollowRecording(recorder)
    educational_job, train_job, optimized_job = record_queueing(recorder)
    record_execution(recorder, educational_job, optimized_job)
    recorder.snapshot("finished")
    recorder.control("queue-remove.json", "remove", train_job)
    recorder.snapshot("after-remove")
    follow.finish()
    recorder.record("error-results-empty.json", ["report", "--json"], expected_exit=1)
    rejected = recorder.state_root / "results/job-fixture/cell-fixture/result-invalid"
    rejected.mkdir(parents=True)
    (rejected / "manifest.json").write_bytes(b"{}")
    recorder.record("error-results-unverified.json", ["report", "--json"], expected_exit=1)


def write_fixture(recorder: FixtureRecorder, name: str, output: bytes, origin: str) -> None:
    (FIXTURE_DIRECTORY / name).write_bytes(output)
    arguments = ["report", "--json"] if name.startswith("report") else ["queue", "pause", "--json"]
    recorder.manifest.append({**manifest_entry(name, arguments, 0, output), "origin": origin})


def validate_fixtures(recorder: FixtureRecorder) -> None:
    """Every current fixture line must satisfy the producer's own published schemas."""

    registry = schema_registry(SCHEMA_DIRECTORY)
    envelopes = jsonschema.Draft202012Validator(
        json.loads(ENVELOPE_SCHEMA.read_text()), registry=registry
    )
    events = jsonschema.Draft202012Validator(
        json.loads(EVENT_SCHEMA.read_text()), registry=registry
    )
    for entry in recorder.manifest:
        if entry["origin"] == "synthetic_unsupported_version":
            continue
        text = (FIXTURE_DIRECTORY / str(entry["file"])).read_text()
        validator = events if str(entry["file"]).endswith(".jsonl") else envelopes
        for line in text.splitlines():
            validator.validate(json.loads(line))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", default="fixture", help="audit label used while recording")
    arguments = parser.parse_args()
    FIXTURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    # The plans are recording inputs, so they are bound before the source snapshot is taken.
    stage_plans()
    source_snapshot = recording_source_snapshot(REPOSITORY_ROOT)
    recorded_at = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    recorder = FixtureRecorder(STATE_PARENT / recorded_at, arguments.actor)
    record_plans(recorder)
    record_lifecycle(recorder)
    recorder.record("readiness-host.json", ["readiness", "--json"], expected_exit=0)
    queued = json.loads((FIXTURE_DIRECTORY / "queue-add-educational.json").read_text())
    report = assemble_measurement_report(queued["data"]["job_id"])
    serialized = (json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n").encode()
    write_fixture(recorder, "report-assembled.json", serialized, "assembled_schema_valid_synthetic")
    unsupported = json.loads((FIXTURE_DIRECTORY / "queue-pause.json").read_text())
    unsupported["schema"] = "kamerton.benchmark-command-envelope/v999"
    write_fixture(
        recorder,
        "unsupported-queue-pause.json",
        canonical_json_bytes(unsupported) + b"\n",
        "synthetic_unsupported_version",
    )
    validate_fixtures(recorder)
    if recording_source_snapshot(REPOSITORY_ROOT) != source_snapshot:
        raise SystemExit("recording source changed during fixture capture; record again")
    manifest = {
        "fixtures": sorted(recorder.manifest, key=lambda entry: str(entry["file"])),
        "recording_source_snapshot": source_snapshot,
        "recorded_at_utc": recorded_at,
        "schema": "kamerton.benchmark-tui-fixture-manifest/v1",
    }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (FIXTURE_DIRECTORY / "manifest.json").write_text(manifest_text)
    print(f"recorded {len(recorder.manifest)} fixtures from state {recorder.state_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
