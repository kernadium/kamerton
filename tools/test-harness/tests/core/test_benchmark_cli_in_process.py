"""In-process coverage of the public benchmark command lifecycle."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest
from benchmark_measurement_support import create_measurement_repository
from benchmark_support import (
    command_environment,
    complete_bundle,
    create_fake_repository,
    queue_revision,
)
from kamerton_benchmark import cli
from kamerton_benchmark.cli import main
from kamerton_benchmark.forward_session import plan_preparation, runtime_observation
from kamerton_benchmark.jsonio import JsonObject, require_array, require_object
from kamerton_benchmark.storage.store import FileStore

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def test_should_complete_public_lifecycle_when_cli_runs_in_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Given: the same authenticated fake engine used by the subprocess boundary tests.
    fake = create_measurement_repository(tmp_path)
    environment = command_environment(fake, block_second=False)
    _configure_command_environment(monkeypatch, environment)

    # When: one caller validates, queues, previews, and executes the public lifecycle.
    plan = _invoke(fake.root, capfd, "plan", "--plan", os.fspath(fake.plan))
    queued = _invoke(
        fake.root,
        capfd,
        "queue",
        "add",
        "--plan",
        os.fspath(fake.plan),
        "--expected-revision",
        "0",
        "--client-request-id",
        "in-process-queue",
    )
    job_id = str(require_object(queued["data"], "queue data")["job_id"])
    listed = _invoke(fake.root, capfd, "queue", "list")
    preview = _invoke(fake.root, capfd, "run", "--job-id", job_id, "--dry-run")
    executed = _invoke(
        fake.root,
        capfd,
        "run",
        "--job-id",
        job_id,
        "--expected-revision",
        str(queue_revision(fake.root)),
        "--client-request-id",
        "in-process-run",
    )
    bundle = complete_bundle(fake.root, job_id, "cell-one")
    verified = _invoke(fake.root, capfd, "verify", "--bundle", os.fspath(bundle))
    reported = _invoke(fake.root, capfd, "report", "--bundle", os.fspath(bundle))
    replayed = _invoke(
        fake.root,
        capfd,
        "run",
        "--job-id",
        job_id,
        "--expected-revision",
        str(queue_revision(fake.root)),
        "--client-request-id",
        "in-process-replay",
    )
    discovered = _invoke(fake.root, capfd, "verify")
    readiness = _invoke(fake.root, capfd, "readiness")

    # Then: every command returns one coherent public envelope over the same durable result.
    assert require_object(plan["data"], "plan data")["plan_id"] == "fake-two-cell-v1"
    assert require_object(listed["data"], "queue list data")["revision"] == 1
    assert require_object(preview["data"], "preview data")["dry_run"] is True
    attempt = require_object(
        require_array(require_object(executed["data"], "run data")["attempts"], "attempts")[0],
        "attempt",
    )
    assert attempt["status"] == "succeeded"
    assert require_object(verified["data"], "verify data")["bundle_count"] == 1
    assert (
        len(require_array(require_object(reported["data"], "report data")["cell_reports"], "cells"))
        == 1
    )
    replay_attempt = require_object(
        require_array(require_object(replayed["data"], "replay data")["attempts"], "attempts")[0],
        "replay attempt",
    )
    assert replay_attempt["skipped_cell_ids"] == ["cell-one"]
    assert require_object(discovered["data"], "discovered verify data")["bundle_count"] == 1
    assert require_object(readiness["data"], "readiness data")["benchmark_fitness_claim"] == "none"


def _configure_command_environment(
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
) -> None:
    for name in (
        "PATH",
        "PYTHONPATH",
        "FAKE_BENCH_LOG",
        "FAKE_BENCH_SENTINEL",
        "FAKE_BENCH_BLOCK",
        "FAKE_BENCH_FAIL_AFTER_BLOCK",
        "KAMERTON_BENCHMARK_MACHINE_LOCK",
    ):
        monkeypatch.setenv(name, environment[name])


def test_should_return_stable_refusals_when_public_cli_preconditions_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Given: an empty valid repository plus unavailable, non-Git, and escaped roots.
    fake = create_fake_repository(tmp_path, ("cell-one",))
    environment = command_environment(fake, block_second=False)
    monkeypatch.setenv("PATH", environment["PATH"])
    missing = tmp_path / "missing"
    not_git = tmp_path / "not-git"
    not_git.mkdir()

    # When: callers violate argument, repository, state, queue, and run-CAS preconditions.
    cases = [
        _invoke_error(capfd, "--json"),
        _invoke_plan_root_error(capfd, fake.plan, missing),
        _invoke_plan_root_error(capfd, fake.plan, not_git),
        _invoke_error(
            capfd,
            "plan",
            "--plan",
            os.fspath(fake.plan),
            "--state-root",
            os.fspath(fake.root / "benchmarks/private"),
            "--repository-root",
            os.fspath(fake.root),
            "--json",
        ),
        _invoke_error(
            capfd,
            "run",
            "--repository-root",
            os.fspath(fake.root),
            "--json",
        ),
    ]
    queued = _invoke(
        fake.root,
        capfd,
        "queue",
        "add",
        "--plan",
        os.fspath(fake.plan),
        "--expected-revision",
        "0",
        "--client-request-id",
        "refusal-queue",
    )
    job_id = str(require_object(queued["data"], "queue data")["job_id"])
    cases.append(
        _invoke_error(
            capfd,
            "run",
            "--job-id",
            job_id,
            "--repository-root",
            os.fspath(fake.root),
            "--json",
        )
    )

    # Then: every failure remains a total JSON envelope with its specific stable code.
    assert [_error_code(envelope) for envelope in cases] == [
        "BENCH_ARGUMENTS",
        "BENCH_REPOSITORY_ROOT",
        "BENCH_REPOSITORY_ROOT",
        "BENCH_STATE_ROOT",
        "BENCH_QUEUE_EMPTY",
        "BENCH_ARGUMENTS",
    ]


def _invoke_plan_root_error(
    capfd: pytest.CaptureFixture[str],
    plan: Path,
    repository_root: Path,
) -> JsonObject:
    return _invoke_error(
        capfd,
        "plan",
        "--plan",
        os.fspath(plan),
        "--repository-root",
        os.fspath(repository_root),
        "--json",
    )


def _invoke(
    repository_root: Path,
    capfd: pytest.CaptureFixture[str],
    *arguments: str,
) -> JsonObject:
    argv: Sequence[str] = (
        *arguments,
        *(
            ["--actor", "operator"]
            if arguments[0] == "run" or (arguments[0] == "queue" and arguments[1] != "list")
            else []
        ),
        "--repository-root",
        os.fspath(repository_root),
        "--json",
    )
    assert main(argv) == 0
    captured = capfd.readouterr()
    assert captured.err == ""
    return require_object(json.loads(captured.out), "command envelope")


def _invoke_error(capfd: pytest.CaptureFixture[str], *arguments: str) -> JsonObject:
    assert main(arguments) == 1
    captured = capfd.readouterr()
    assert captured.err == ""
    return require_object(json.loads(captured.out), "error envelope")


def _error_code(envelope: JsonObject) -> object:
    error = require_object(require_array(envelope["errors"], "errors")[0], "error")
    return error["code"]


def test_should_pass_observation_reference_when_preparation_cli_parses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the ordinary public parser and a preparation implementation that records its input.
    observed: list[object] = []

    def record_call(*_args: object, **kwargs: object) -> JsonObject:
        observed.append(kwargs)
        return {}

    monkeypatch.setattr(cli, "prepare_session_plan", record_call)
    arguments = cli._create_parser().parse_args(
        [
            "prepare-session-plan",
            "--settings",
            "settings.json",
            "--lock",
            "/machine.lock",
            "--runtime-observation",
            "build/observation/runtime-identity.json",
        ]
    )
    # When: executing the preparation CLI command handler.
    cli._prepare_session_plan_command(arguments, _REPOSITORY_ROOT, cast(FileStore, None))
    # Then: the input is explicit, not inferred from the most recent prior benchmark.
    assert observed == [
        {
            "options": plan_preparation.PreparationOptions(
                runtime_observation=Path("build/observation/runtime-identity.json"),
            )
        }
    ]


def test_should_forward_fitness_check_when_observe_session_runtime_cli_parses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the public parser and a stubbed observation handler capturing forwarded options.
    recorded: list[object] = []

    def record_call(*_args: object, **kwargs: object) -> JsonObject:
        recorded.append(kwargs)
        return {}

    monkeypatch.setattr(cli, "observe_session_runtime", record_call)
    arguments = cli._create_parser().parse_args(
        [
            "observe-session-runtime",
            "--settings",
            "settings.json",
            "--lock",
            "/machine.lock",
            "--fitness-check",
            "cpu_busy_percent_max=off",
            "--fitness-check",
            "mains_required=off",
        ]
    )
    # When: executing the runtime-observation CLI dispatch.
    cli._observe_session_runtime_command(arguments, _REPOSITORY_ROOT, cast(FileStore, None))
    # Then: normalized fitness overrides reach observe_session_runtime cleanly.
    assert recorded == [
        {
            "options": runtime_observation.ObservationOptions(
                fitness_overrides=("cpu_busy_percent_max=off", "mains_required=off"),
            )
        }
    ]
