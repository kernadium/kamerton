"""dotnet_optimized queued dispatch and independent artifact replay using only fake engines."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import benchmark_source_support
import pytest
from benchmark_optimized_fake import optimized_fake_source
from benchmark_source_support import permit_source_git_only
from benchmark_support import (
    benchmark_command,
    command_environment,
    complete_bundle,
    create_fake_repository,
    queue_fake_job,
    run_benchmark_command,
)
from benchmark_train_support import create_training_repository
from kamerton_benchmark.jsonio import load_json, require_array, require_object
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_smoke.source_inputs import _GitSource


def test_should_allow_source_replay_when_actual_git_query_preserves_protections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an isolated Git worktree and the actual immutable-source query boundary.
    git = benchmark_source_support._git_executable()
    root = tmp_path.resolve()
    subprocess.run([str(git), "--no-optional-locks", "init", "--quiet", str(root)], check=True)
    source_queries = permit_source_git_only(monkeypatch)
    # When: production constructs its protected Git argv and the fixture forwards it unchanged.
    observed = _GitSource(root, git).run("rev-parse", "--show-toplevel")
    # Then: exact protections, root and immutable query survive without any engine execution.
    assert Path(observed.decode().strip()) == root
    assert source_queries == [
        (
            str(git),
            "--no-optional-locks",
            "--no-replace-objects",
            "-C",
            str(root),
            "rev-parse",
            "--show-toplevel",
        )
    ]


@pytest.mark.parametrize(
    ("fault", "message"),
    (
        ("empty", "Git command is empty"),
        ("foreign-executable", "non-Git process"),
        ("missing-lock-option", "Git protections differ"),
        ("missing-replacement-option", "Git protections differ"),
        ("crossed-options", "Git protections differ"),
        ("missing-query", "worktree or query is absent"),
        ("option-as-root", "not a resolved directory"),
        ("relative-root", "not a resolved directory"),
        ("mutable-command", "not an immutable object query"),
    ),
    ids=(
        "empty-command",
        "foreign-executable",
        "missing-lock-option",
        "missing-replacement-option",
        "crossed-options",
        "missing-query",
        "option-as-root",
        "relative-root",
        "mutable-command",
    ),
)
def test_should_refuse_source_replay_when_git_invocation_is_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, message: str
) -> None:
    # Given: one malformed invocation and a subprocess boundary that must never be reached.
    git = str(benchmark_source_support._git_executable())
    protections = ["--no-optional-locks", "--no-replace-objects", "-C"]
    root = str(tmp_path.resolve())
    commands = {
        "empty": [],
        "foreign-executable": [sys.executable, *protections, root, "rev-parse"],
        "missing-lock-option": [git, *protections[1:], root, "rev-parse"],
        "missing-replacement-option": [git, protections[0], "-C", root, "rev-parse"],
        "crossed-options": [git, protections[1], protections[0], "-C", root, "rev-parse"],
        "missing-query": [git, *protections, root],
        "option-as-root": [git, *protections, "-c", "rev-parse"],
        "relative-root": [git, *protections, ".", "rev-parse"],
        "mutable-command": [git, *protections, root, "reset", "--hard"],
    }
    forwarded = []

    def forbidden(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        forwarded.append((args, kwargs))
        raise RuntimeError("malformed replay command escaped its guard")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    source_queries = permit_source_git_only(monkeypatch)
    # When: the authored malformed command reaches the same forwarding guard as real replay.
    with pytest.raises(AssertionError, match=message):
        subprocess.Popen(commands[fault])
    # Then: neither retained source-query claims nor external processes are fabricated.
    assert source_queries == []
    assert forwarded == []


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param("capabilities_fallback", id="capabilities-fallback"),
        pytest.param("capabilities_vector", id="capabilities-vector"),
        pytest.param("train", id="train"),
    ],
)
def test_should_replay_queued_dotnet_work_when_optimized_adapter_dispatches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    # Given: a committed fake dotnet_optimized route with the existing ordinary diagnostic plan.
    source = optimized_fake_source(lanes=None if operation == "capabilities_fallback" else 16)
    fake = (
        create_training_repository(tmp_path, engine_id="dotnet_optimized", source=source)
        if operation == "train"
        else create_fake_repository(
            tmp_path, ("cell-one",), engine_id="dotnet_optimized", source=source
        )
    )
    environment = command_environment(fake, block_second=False)
    job_id = queue_fake_job(fake, environment, "optimized-adapter-job")
    # When: replay authenticates retained source Git objects but never launches an engine.
    result = run_benchmark_command(
        benchmark_command(
            fake,
            "run",
            "--job-id",
            job_id,
            "--expected-revision",
            "1",
            "--client-request-id",
            "optimized-adapter-run",
        ),
        fake.root,
        environment,
    )
    bundle = complete_bundle(fake.root, job_id, "cell-one")
    source_queries = permit_source_git_only(monkeypatch)
    receipt = verify_result_bundle(bundle)
    assert source_queries
    raw = load_json(bundle / "raw.json", "raw", canonical=True)
    binding = require_object(raw["binding"], "binding")
    # Then: closed optimized assembly and vector scopes survive, with no qualification claim.
    attempts = require_array(require_object(result["data"], "result")["attempts"], "attempts")
    assert require_object(attempts[0], "attempt")["status"] == "succeeded"
    assert binding["engine_id"] == "dotnet_optimized"
    outputs = require_array(binding["build_outputs"], "actual retained outputs")
    assembly = [
        require_object(value, "output")
        for value in outputs
        if str(require_object(value, "output")["path"]).endswith("Kamerton.Optimized.dll")
    ]
    assert len(assembly) == 1 and assembly[0]["sha256"] == binding["producer_identity_sha256"]
    assert not any(
        str(require_object(value, "output")["path"]).endswith("Kamerton.Educational.dll")
        for value in outputs
    )
    assert receipt["hardware_probed"] is False and receipt["measurement_claim"] == "none"
    assert raw["publication_eligible"] is False
    if operation == "train":
        assert raw["qualification"] == "unqualified"
