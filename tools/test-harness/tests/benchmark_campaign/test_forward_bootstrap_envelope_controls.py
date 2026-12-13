"""Negative controls for reference-answer child command-envelope validation in batch-1 bootstrap."""

from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import closing
from pathlib import Path

import pytest
from forward_session.reference.reference_support import write_plan
from kamerton_benchmark.benchmark_campaign.forward_bootstrap import (
    default_compute_answers,
    maybe_bootstrap_batch1,
)
from kamerton_benchmark.benchmark_campaign.forward_support import NO_ANSWER_CODE, NO_ANSWER_REASON
from kamerton_benchmark.benchmark_campaign.selection import CampaignRoute, select_campaign_routes
from kamerton_benchmark.benchmark_campaign.state import (
    CAMPAIGN_STATE_FILENAME,
    load_or_init_campaign_state,
)
from kamerton_benchmark.forward_session.reference_weights import WEIGHTS_DIRECTORY
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.machine.readiness import observe_readiness
from kamerton_benchmark.storage.store import FileStore

from benchmark_campaign.campaign_test_support import (
    create_campaign_fixture_repo,
    stage_bundle_report,
)


def _valid_success_stdout() -> bytes:
    payload: JsonObject = {
        "kind": "reference_answers",
        "weights": {"byte_count": 1024, "sha256": "a" * 64},
        "answers": [
            {
                "answer": {
                    "path": "build/benchmark/reference-answers/0123456789abcdef/answer.json",
                    "byte_count": 512,
                    "sha256": "b" * 64,
                },
                "existing": False,
            }
        ],
        "weights_load_elapsed_ns": 1234,
        "initialization_cross_check": None,
    }
    return json.dumps(
        {
            "command": "reference-answer",
            "data": payload,
            "errors": [],
            "schema": "kamerton.benchmark-command-envelope/v1",
            "status": "success",
        }
    ).encode("utf-8")


def _invalid_receipt_case(case: str) -> tuple[int, bytes, bytes, str | None]:
    cases: dict[str, tuple[int, bytes, bytes, str | None]] = {
        "schemaless-empty-data": (
            0,
            json.dumps({"status": "success", "data": {}}).encode("utf-8"),
            b"",
            None,
        ),
        "wrong-command-readiness": (
            0,
            json.dumps(
                {
                    "command": "readiness",
                    "data": observe_readiness(),
                    "errors": [],
                    "schema": "kamerton.benchmark-command-envelope/v1",
                    "status": "success",
                }
            ).encode("utf-8"),
            b"",
            None,
        ),
        "error-envelope-exit-zero": (
            0,
            json.dumps(
                {
                    "command": "reference-answer",
                    "data": None,
                    "errors": [{"code": "BENCH_REFERENCE_WEIGHTS", "message": "wrong exit"}],
                    "schema": "kamerton.benchmark-command-envelope/v1",
                    "status": "error",
                }
            ).encode("utf-8"),
            b"",
            "wrong exit",
        ),
        "invalid-command-error": (
            1,
            json.dumps(
                {
                    "command": "invalid",
                    "data": None,
                    "errors": [
                        {"code": "BENCH_REFERENCE_WEIGHTS", "message": "pre-dispatch refusal"}
                    ],
                    "schema": "kamerton.benchmark-command-envelope/v1",
                    "status": "error",
                }
            ).encode("utf-8"),
            b"",
            "pre-dispatch refusal",
        ),
        "non-utf8-stdout": (1, b"\xff\xfe\x80", b"", None),
        "non-utf8-stderr": (1, b"", b"child-err:\xff\xfe", "child-err:"),
        "empty-answers-list": (
            0,
            json.dumps(
                {
                    "command": "reference-answer",
                    "data": {
                        "kind": "reference_answers",
                        "weights": {"byte_count": 1024, "sha256": "a" * 64},
                        "answers": [],
                        "weights_load_elapsed_ns": None,
                        "initialization_cross_check": None,
                    },
                    "errors": [],
                    "schema": "kamerton.benchmark-command-envelope/v1",
                    "status": "success",
                }
            ).encode("utf-8"),
            b"",
            None,
        ),
    }
    return cases[case]


def _cold_canary_entry(route_id: str, bundle_rel: str) -> JsonObject:
    return {
        "route_id": route_id,
        "status": "failed",
        "error_code": NO_ANSWER_CODE,
        "result_bundle": bundle_rel,
        "reference_check": {
            "outcome": "unverified",
            "reason": NO_ANSWER_REASON,
            "compared_value_count": 0,
            "retained": False,
        },
    }


def test_should_propagate_child_error_envelope_when_reference_answer_returns_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a repository plan whose reference-answer child exits 1 with a valid error envelope.
    repo_root = tmp_path / "repo"
    plan_rel = write_plan(repo_root, input_count=1, step_count=2, batch_size=1)
    weights_dir = repo_root / "build/benchmark" / WEIGHTS_DIRECTORY
    error_envelope = json.dumps(
        {
            "command": "reference-answer",
            "data": None,
            "errors": [{"code": "BENCH_REFERENCE_WEIGHTS", "message": "cached weights absent"}],
            "schema": "kamerton.benchmark-command-envelope/v1",
            "status": "error",
        }
    ).encode("utf-8")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd, 1, stdout=error_envelope, stderr=b""
        ),
    )

    # When: default_compute_answers parses the structured error envelope.
    with pytest.raises(BenchmarkError) as structured_exc:
        default_compute_answers(repo_root, repo_root / plan_rel, weights_dir, None)

    # Then: the exact structured error code and message are preserved.
    assert structured_exc.value.code == "BENCH_REFERENCE_WEIGHTS"
    assert "cached weights absent" in str(structured_exc.value)


def test_should_fail_closed_when_reference_answer_child_crashes_or_weights_dir_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a repository plan with an invalid weights directory and a crashing child process.
    repo_root = tmp_path / "repo"
    plan_rel = write_plan(repo_root, input_count=1, step_count=2, batch_size=1)
    weights_dir = repo_root / "build/benchmark" / WEIGHTS_DIRECTORY
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd, 2, stdout=b"", stderr=b"unhandled child failure"
        ),
    )

    # When: default_compute_answers runs with a bad weights leaf name or a crashing child.
    with pytest.raises(BenchmarkError) as bad_dir_exc:
        default_compute_answers(repo_root, repo_root / plan_rel, repo_root / "build/other", None)
    with pytest.raises(BenchmarkError) as crash_exc:
        default_compute_answers(repo_root, repo_root / plan_rel, weights_dir, None)

    # Then: both paths fail closed with their expected error codes and diagnostics.
    assert bad_dir_exc.value.code == "BENCH_REFERENCE_WEIGHTS"
    assert crash_exc.value.code == "BENCH_REFERENCE_ANSWER"
    assert "exit=2" in str(crash_exc.value)
    assert "unhandled child failure" in str(crash_exc.value)


@pytest.mark.parametrize(
    "case",
    [
        "schemaless-empty-data",
        "wrong-command-readiness",
        "empty-answers-list",
        "error-envelope-exit-zero",
        "invalid-command-error",
        "non-utf8-stdout",
        "non-utf8-stderr",
    ],
    ids=[
        "schemaless-empty-data",
        "wrong-command-readiness",
        "empty-answers-list",
        "error-envelope-exit-zero",
        "invalid-command-error",
        "non-utf8-stdout",
        "non-utf8-stderr",
    ],
)
def test_should_leave_generation_pending_when_child_returns_invalid_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    # Given: a cold batch-1 canary whose first child returns an invalid receipt and second succeeds.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    plan_rel = write_plan(repo_root, input_count=1, step_count=2, batch_size=1)
    state_root = repo_root / "build/benchmark"
    bundle_rel = "bundles/canary-invalid"
    canary_route = select_campaign_routes(repo_root, routes=("dotnet-optimized",))[0][0]
    first_entry = _cold_canary_entry(canary_route.route_id, bundle_rel)
    bad_code, bad_stdout, bad_stderr, expected_snippet = _invalid_receipt_case(case)
    responses = [(bad_code, bad_stdout, bad_stderr), (0, _valid_success_stdout(), b"")]
    child_calls = 0
    recheck_calls: list[str] = []

    def _fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        nonlocal child_calls
        returncode, stdout, stderr = responses[child_calls]
        child_calls += 1
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)

    def _recheck(route: CampaignRoute, _attempt: int, _request_id: str) -> JsonObject:
        recheck_calls.append(route.route_id)
        return {**first_entry, "status": "succeeded", "error_code": None}

    with closing(FileStore(state_root)) as store:
        bundle_dir = stage_bundle_report(store, bundle_rel)
        shutil.copyfile(repo_root / plan_rel, bundle_dir / "plan.json")
        handle, _resumed = load_or_init_campaign_state(
            repo_root, store.root.resolve(strict=True) / CAMPAIGN_STATE_FILENAME
        )
        monkeypatch.setattr(subprocess, "run", _fake_run)

        # When: bootstrap runs once against the invalid receipt and then retries on a valid receipt.
        with pytest.raises(BenchmarkError) as exc_info:
            maybe_bootstrap_batch1(
                repo_root,
                store,
                handle,
                (canary_route, first_entry),
                (_recheck, default_compute_answers, lambda: False),
            )
        persisted_after_fail = json.loads(handle.path.read_text(encoding="utf-8"))
        generated_after_fail = handle.state.get("batch1_answer_generated")
        recheck_after_fail = list(recheck_calls)
        _retry_entry, executed = maybe_bootstrap_batch1(
            repo_root,
            store,
            handle,
            (canary_route, first_entry),
            (_recheck, default_compute_answers, lambda: False),
        )

        # Then: the invalid receipt leaves generation pending and the retry computes and rechecks.
        assert exc_info.value.code == "BENCH_REFERENCE_ANSWER"
        if expected_snippet is not None:
            assert expected_snippet in str(exc_info.value)
        assert generated_after_fail is not True
        assert persisted_after_fail.get("batch1_answer_generated") is not True
        assert recheck_after_fail == []
        assert child_calls == len(responses)
        assert handle.state.get("batch1_answer_generated") is True
        assert recheck_calls == [canary_route.route_id]
        assert executed == 1
