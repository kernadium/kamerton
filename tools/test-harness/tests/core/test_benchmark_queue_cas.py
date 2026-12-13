"""Focused durable queue CAS and supersession tests."""

from __future__ import annotations

import json
import subprocess
from contextlib import closing, nullcontext
from pathlib import Path

import pytest
from benchmark_support import (
    benchmark_command,
    command_environment,
    create_fake_repository,
)
from kamerton_benchmark.cli import main
from kamerton_benchmark.jsonio import BenchmarkError, require_array, require_integer, require_object
from kamerton_benchmark.models import BenchmarkPlan, find_queue_cell, load_plan
from kamerton_benchmark.storage.queue_control import control_queue
from kamerton_benchmark.storage.store import ATTEMPT_SCHEMA, FileStore

_REQUEST_COUNT_AFTER_DEFAULT_DISPATCH = 4


def _record_prior_attempt(store: FileStore, plan: BenchmarkPlan, status: str) -> tuple[str, str]:
    """Create real CAS intent/claim history, with an optional immutable terminal receipt."""
    added, _ = store.add_job(plan, expected_revision=0, client_request_id="prior-add")
    job = str(added["job_id"])
    attempt = store.begin_attempt(
        job, expected_revision=1, client_request_id="prior-run", retry_abandoned=False
    )
    store.claim_cell(job, "cell-one", attempt, retry_abandoned=False, abandoned=lambda _old: False)
    if status not in {"interrupted", "running"}:
        store.write_attempt(
            attempt,
            {
                "schema": ATTEMPT_SCHEMA,
                "attempt_id": attempt,
                "job_id": job,
                "status": status,
                "error_code": "TEST_ONLY_FAILURE" if status == "failed" else None,
            },
        )
    return job, attempt


@pytest.mark.parametrize(
    "status",
    ["succeeded", "failed", "cancelled", "superseded", "interrupted"],
    ids=["succeeded", "failed", "cancelled", "superseded", "interrupted"],
)
@pytest.mark.parametrize("retry_abandoned", [False, True], ids=["ordinary", "retry-flag-alone"])
def test_should_dispatch_only_queued_intents_when_default_run_follows_old_attempts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], status: str, retry_abandoned: bool
) -> None:
    # Given: A prior attempt with stale running cell intent, followed by a fresh queued job.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        plan = load_plan(fake.root, fake.plan)
        old_job, _ = _record_prior_attempt(store, plan, status)
        fresh, _ = store.add_job(plan, expected_revision=3, client_request_id="fresh-add")
        old_evidence = {path: path.read_bytes() for path in store.attempts_path.glob("*.json")}
        # The fresh job's normal load failure exercises real dispatch/CAS without engine execution.
        fake.plan.unlink()
        arguments = [
            "run",
            "--repository-root",
            str(fake.root),
            "--json",
            "--expected-revision",
            "4",
            "--client-request-id",
            "default-run",
        ]
        if retry_abandoned:
            arguments.append("--retry-abandoned")
        # When: The public command dispatches without naming a historical job explicitly.
        assert main(arguments) == 1
        envelope = json.loads(capsys.readouterr().out)
        # Then: Only the queued job gets a new terminal attempt; old evidence/cells are untouched.
        assert envelope["errors"][0]["code"] == "BENCH_JOB_FAILED"
        state = store.load_queue()
        requests = require_array(state["requests"], "requests")
        assert len(requests) == _REQUEST_COUNT_AFTER_DEFAULT_DISPATCH
        assert require_object(requests[-1], "run")["job_id"] == fresh["job_id"]
        rows = store.job_statuses(state)
        assert [row["status"] for row in rows] == [status, "failed"]
        assert rows[0]["job_id"] == old_job
        assert rows[1]["error_code"] == "BENCH_PLAN_PATH"
        assert all(path.read_bytes() == payload for path, payload in old_evidence.items())
        assert not fake.log.exists()


@pytest.mark.parametrize(
    "status",
    ["succeeded", "failed", "interrupted", "running"],
    ids=["succeeded", "failed", "interrupted", "running"],
)
def test_should_keep_explicit_retry_selection_when_only_default_dispatch_is_filtered(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], status: str
) -> None:
    # Given: A historical or active intent with no newly queued job.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        job, _ = _record_prior_attempt(store, load_plan(fake.root, fake.plan), status)
        arguments = ["run", "--dry-run", "--json", "--repository-root", str(fake.root)]
        with store.runner_authority() if status == "running" else nullcontext():
            before = store.queue_path.read_bytes()
            # When: Default dry selection is empty, but an explicit retry names the old intent.
            assert main(arguments) == 1
            assert json.loads(capsys.readouterr().out)["errors"][0]["code"] == "BENCH_QUEUE_EMPTY"
            assert main([*arguments, "--job-id", job, "--retry-abandoned"]) == 0
            selected = json.loads(capsys.readouterr().out)
        # Then: Explicit selection remains visible without a claim, retry or state rewrite.
        assert selected["data"]["job_ids"] == [job]
        assert store.queue_path.read_bytes() == before
        assert not fake.log.exists()


@pytest.mark.parametrize(
    "status",
    ["queued", "succeeded", "failed", "cancelled", "superseded", "interrupted"],
    ids=["queued", "succeeded", "failed", "cancelled", "superseded", "interrupted"],
)
@pytest.mark.parametrize("active", [False, True], ids=["idle", "kernel-owned-dispatch"])
def test_should_remove_only_inactive_intents_when_cells_retain_their_original_claims(
    tmp_path: Path, status: str, active: bool
) -> None:
    # Given: A real queue/CAS history; terminal and orphaned cells still say running.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    with closing(FileStore(tmp_path / "state")) as store:
        plan = load_plan(fake.root, fake.plan)
        if status == "queued":
            added, _ = store.add_job(plan, expected_revision=0, client_request_id="queued-add")
            job = str(added["job_id"])
        else:
            job, _ = _record_prior_attempt(store, plan, status)
        original = store.load_queue()
        revision = require_integer(original["revision"], 0, (1 << 53) - 1, "revision")
        original_bytes = store.queue_path.read_bytes()
        evidence = {path: path.read_bytes() for path in store.attempts_path.glob("*.json")}
        with store.runner_authority() if active else nullcontext():
            # When: Removal acquires actual kernel authority before applying its CAS.
            if active:
                with pytest.raises(BenchmarkError) as caught:
                    control_queue(store, "remove", job, revision, "remove")
                assert caught.value.code == "BENCH_RUNNER_ACTIVE"
                assert "locked" in str(caught.value)
            else:
                applied = control_queue(store, "remove", job, revision, "remove")
                repeated = control_queue(store, "remove", job, revision, "remove")
                assert applied["changed"] is True and repeated["changed"] is False
                assert (
                    applied["resulting_revision"] == repeated["resulting_revision"] == revision + 1
                )
        # Then: Busy refusal is read-only; inactive removal only tombstones intent, never evidence.
        after = store.load_queue()
        before_job = require_object(require_array(original["jobs"], "jobs")[0], "job")
        after_job = require_object(require_array(after["jobs"], "jobs")[0], "job")
        assert after_job == {**before_job, "removed": not active}
        if active:
            assert store.queue_path.read_bytes() == original_bytes
        assert {path: path.read_bytes() for path in store.attempts_path.glob("*.json")} == evidence
        assert not fake.log.exists()


def test_should_confine_private_state_when_custom_root_is_supplied(tmp_path: Path) -> None:
    # Given: one valid repository, one generated-state descendant, and one tracked-tree path.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    environment = command_environment(fake, block_second=False)
    allowed = fake.root / "build/benchmark/nested"
    rejected = fake.root / "benchmarks/private-state"
    # When: each path is supplied through the public command boundary.
    accepted_process = subprocess.run(
        benchmark_command(
            fake,
            "plan",
            "--plan",
            str(fake.plan),
            "--state-root",
            str(allowed),
        ),
        check=False,
        capture_output=True,
        env=environment,
    )
    rejected_process = subprocess.run(
        benchmark_command(
            fake,
            "plan",
            "--plan",
            str(fake.plan),
            "--state-root",
            str(rejected),
        ),
        check=False,
        capture_output=True,
        env=environment,
    )
    # Then: generated state is admitted below build/benchmark and tracked inputs stay untouched.
    assert accepted_process.returncode == 0
    assert allowed.is_dir()
    assert rejected_process.returncode == 1
    rejected_envelope = json.loads(rejected_process.stdout)
    assert rejected_envelope["errors"][0]["code"] == "BENCH_STATE_ROOT"
    assert not rejected.exists()


def test_should_retain_supersession_history_when_retries_are_chained(
    tmp_path: Path,
) -> None:
    # Given: one queued cell claimed by its first execution attempt.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    plan = load_plan(fake.root, fake.plan.relative_to(fake.root))
    store = FileStore(fake.root / "build/benchmark")
    try:
        added, changed = store.add_job(plan, expected_revision=0, client_request_id="queue-add")
        assert changed is True
        job_id = str(added["job_id"])
        first = store.begin_attempt(
            job_id,
            expected_revision=1,
            client_request_id="first-owner",
            retry_abandoned=False,
        )
        assert (
            store.claim_cell(
                job_id,
                "cell-one",
                first,
                retry_abandoned=False,
                abandoned=lambda _attempt_id: False,
            )
            is None
        )
        # When: two explicit abandoned retries successively claim the same cell.
        second = store.begin_attempt(
            job_id,
            expected_revision=3,
            client_request_id="second-owner",
            retry_abandoned=True,
        )
        assert (
            store.claim_cell(
                job_id,
                "cell-one",
                second,
                retry_abandoned=True,
                abandoned=lambda _attempt_id: True,
            )
            == first
        )
        third = store.begin_attempt(
            job_id,
            expected_revision=5,
            client_request_id="third-owner",
            retry_abandoned=True,
        )
        assert (
            store.claim_cell(
                job_id,
                "cell-one",
                third,
                retry_abandoned=True,
                abandoned=lambda _attempt_id: True,
            )
            == second
        )

        # Then: both displaced owners remain durable and classify stale termination honestly.
        cell = find_queue_cell(store.load_queue(), job_id, "cell-one")
        assert cell["superseded_attempt_ids"] == [first, second]
        terminal = store.finish_attempt(
            job_id,
            first,
            {
                "attempt_id": first,
                "error_code": "BENCH_ENGINE_EXIT",
                "schema": ATTEMPT_SCHEMA,
                "status": "failed",
            },
        )
        assert terminal["error_code"] == "BENCH_ATTEMPT_SUPERSEDED"
        assert terminal["status"] == "superseded"
    finally:
        store.close()


@pytest.mark.parametrize(
    ("retry_abandoned", "abandoned_result"),
    [
        pytest.param(False, True, id="normal-runner"),
        pytest.param(True, False, id="explicit-retry-live-owner"),
    ],
)
def test_should_refuse_contender_when_cell_owner_is_live(
    tmp_path: Path, retry_abandoned: bool, abandoned_result: bool
) -> None:
    # Given: one queued cell with a live execution owner.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    plan = load_plan(fake.root, fake.plan.relative_to(fake.root))
    store = FileStore(fake.root / "build/benchmark")
    try:
        added, _changed = store.add_job(plan, expected_revision=0, client_request_id="queue-add")
        job_id = str(added["job_id"])
        owner = store.begin_attempt(
            job_id,
            expected_revision=1,
            client_request_id="live-owner",
            retry_abandoned=False,
        )
        store.claim_cell(
            job_id,
            "cell-one",
            owner,
            retry_abandoned=False,
            abandoned=lambda _attempt_id: False,
        )
        # When: a normal runner or explicit retry begins a competing attempt.
        contender = store.begin_attempt(
            job_id,
            expected_revision=3,
            client_request_id=f"contender-{retry_abandoned}",
            retry_abandoned=retry_abandoned,
        )
        # Then: the contender cannot claim without the required abandoned-owner predicate.
        with pytest.raises(BenchmarkError) as caught_error:
            store.claim_cell(
                job_id,
                "cell-one",
                contender,
                retry_abandoned=retry_abandoned,
                abandoned=lambda _attempt_id: abandoned_result,
            )
        assert caught_error.value.code == "BENCH_CELL_RUNNING"
    finally:
        store.close()
