"""Tests for pinned child-process execution of Batch-1 reference-answer bootstrap."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from forward_session.reference.reference_support import (
    SOURCE_ROOT,
    answer_output,
    cache_weights,
    compute_answers,
    initialized_weights,
    prepare_weights,
    stored_answer,
    write_plan,
    write_result,
)
from kamerton_benchmark.benchmark_campaign.forward_bootstrap import default_compute_answers
from kamerton_benchmark.forward_session.reference_answer import ANSWER_DIRECTORY, reference_profile
from kamerton_benchmark.forward_session.reference_record import check_path
from kamerton_benchmark.forward_session.reference_weights import (
    WEIGHTS_DIRECTORY,
    keep_initial_weights,
)
from kamerton_benchmark.hardware_limits.campaign_probe_state import atomic_write_canonical_json
from kamerton_benchmark.jsonio import JsonObject, load_json, require_object
from kamerton_benchmark.storage.store import FileStore

from benchmark_campaign.campaign_test_support import create_campaign_fixture_repo

_UNPINNED_COORDINATOR_SCRIPT = """
import json, os, sys
from contextlib import closing
from pathlib import Path
from kamerton_benchmark.benchmark_campaign.forward_bootstrap import (
    default_compute_answers,
    maybe_bootstrap_batch1,
)
from kamerton_benchmark.benchmark_campaign.forward_support import build_forward_entry_from_bundle
from kamerton_benchmark.benchmark_campaign.selection import select_campaign_routes
from kamerton_benchmark.benchmark_campaign.state import (
    CAMPAIGN_STATE_FILENAME,
    load_or_init_campaign_state,
)
from kamerton_benchmark.forward_session.reference_examples import compute_plan_answers
from kamerton_benchmark.forward_session.reference_weights import WEIGHTS_DIRECTORY
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.storage.store import FileStore

repo_root = Path(sys.argv[1])
state_root = Path(sys.argv[2])
bundle_rel = sys.argv[3]
weights_sha = sys.argv[4]
plan_abs = state_root / bundle_rel / "plan.json"
env_before = dict(os.environ)

in_process_error = None
try:
    compute_plan_answers(repo_root, plan_abs, state_root / WEIGHTS_DIRECTORY, selected=weights_sha)
except BenchmarkError as err:
    in_process_error = err.code

canary_route = select_campaign_routes(repo_root, routes=("dotnet-optimized",))[0][0]
terminal_attempt = {
    "job_id": "job-reference",
    "attempt_id": "att-canary-1",
    "result_bundles": [bundle_rel],
    "scheduler_wall_duration_ns": 5_000_000,
}

with closing(FileStore(state_root)) as store:
    resolved_store = store.root.resolve(strict=True)
    handle, _resumed = load_or_init_campaign_state(
        repo_root, resolved_store / CAMPAIGN_STATE_FILENAME
    )
    first_entry = build_forward_entry_from_bundle(
        repo_root, store, canary_route, terminal_attempt, None
    )

    def _recheck(route, _attempt, _request_id):
        recheck_attempt = {**terminal_attempt, "attempt_id": "att-canary-2"}
        return build_forward_entry_from_bundle(repo_root, store, route, recheck_attempt, None)

    final_entry, executed = maybe_bootstrap_batch1(
        repo_root,
        store,
        handle,
        (canary_route, first_entry),
        (_recheck, default_compute_answers, lambda: False),
    )
    record = handle.state.get("batch1_answer_record")
    print(json.dumps({
        "in_process_error": in_process_error,
        "first_error_code": first_entry.get("error_code"),
        "executed": executed,
        "final_status": final_entry.get("status"),
        "final_error_code": final_entry.get("error_code"),
        "final_check": final_entry.get("reference_check"),
        "answer_generated": handle.state.get("batch1_answer_generated"),
        "recheck_done": handle.state.get("batch1_canary_recheck_done"),
        "record_kind": record.get("kind") if isinstance(record, dict) else None,
        "env_unchanged": dict(os.environ) == env_before,
    }))
"""


def _expected_pinned_env(root: Path, parent: dict[str, str]) -> dict[str, str]:
    controls = require_object(reference_profile(root)["controls"], "pinned controls")
    expected = dict(parent)
    for name, value in controls.items():
        if value is None:
            expected.pop(name, None)
        elif isinstance(value, str):
            expected[name] = value
    return expected


def _valid_reference_answers_payload() -> JsonObject:
    return {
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


def _stage_cold_forward_bundle(
    repo_root: Path, state_root: Path, plan_rel: Path
) -> tuple[str, str]:
    """Build a real cold batch-1 bundle with genuine canonical output and zero stored answers."""
    weights_bytes = initialized_weights(repo_root)
    weights_digest = cache_weights(repo_root, weights_bytes)
    compute_answers(repo_root, plan_rel)
    expected_output = answer_output(repo_root, 0)
    shutil.rmtree(repo_root / ANSWER_DIRECTORY)

    with closing(FileStore(state_root)) as store:
        resolved_store = store.root.resolve(strict=True)
        prep_bundle = prepare_weights(repo_root, store, weights_bytes)
        keep_initial_weights(
            store, prep_bundle, {"report_kind": "benchmark", "forward_session": {}}
        )
        bundle_dir = write_result(resolved_store, repo_root, [(4, expected_output, weights_digest)])
        report = load_json(bundle_dir / "report.json", "result report")
        report["inference_speed"] = {"status": "observed", "median_ns": "123456"}
        atomic_write_canonical_json(bundle_dir / "report.json", report)
        shutil.copyfile(repo_root / plan_rel, bundle_dir / "plan.json")
        shutil.copytree(prep_bundle / "preparation", bundle_dir / "preparation")
        return bundle_dir.relative_to(resolved_store).as_posix(), str(weights_digest["sha256"])


def test_should_pass_parent_env_plus_pinned_controls_when_spawning_answer_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an unpinned coordinator environment with null controls set and pinned controls wrong.
    repo_root = tmp_path / "repo"
    plan_rel = write_plan(repo_root, input_count=1, step_count=2, batch_size=1)
    state_root = repo_root / "build/benchmark"
    weights_dir = state_root / WEIGHTS_DIRECTORY
    controls = require_object(reference_profile(repo_root)["controls"], "pinned controls")
    for name, value in controls.items():
        if value is None:
            monkeypatch.setenv(name, f"parent-{name}")
        elif name == "OPENBLAS_NUM_THREADS":
            monkeypatch.setenv(name, "8")
        else:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAMERTON_BOOTSTRAP_TEST_SENTINEL", "preserve-parent")
    parent_before = dict(os.environ)
    expected_child_env = _expected_pinned_env(repo_root, parent_before)

    captured_calls: list[tuple[list[str], dict[str, str]]] = []
    payload = _valid_reference_answers_payload()
    envelope_bytes = json.dumps(
        {
            "command": "reference-answer",
            "data": payload,
            "errors": [],
            "schema": "kamerton.benchmark-command-envelope/v1",
            "status": "success",
        }
    ).encode("utf-8")

    def _fake_run(
        cmd: list[str],
        *,
        env: dict[str, str],
        capture_output: bool = False,
        check: bool = False,
    ) -> subprocess.CompletedProcess[bytes]:
        assert capture_output and not check
        captured_calls.append((list(cmd), dict(env)))
        return subprocess.CompletedProcess(cmd, 0, stdout=envelope_bytes, stderr=b"")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    # When: default_compute_answers runs with explicit weights and without weights selection.
    selected_sha = "a" * 64
    result_with_weights = default_compute_answers(
        repo_root, repo_root / plan_rel, weights_dir, selected_sha
    )
    result_without_weights = default_compute_answers(
        repo_root, repo_root / plan_rel, weights_dir, None
    )

    # Then: child receives exact parent env + NUMERICS-001 controls and parent env is untouched.
    assert result_with_weights == payload
    assert result_without_weights == payload
    [(cmd_with, env_with), (cmd_without, env_without)] = captured_calls
    assert cmd_with == [
        sys.executable,
        "-m",
        "kamerton_benchmark",
        "reference-answer",
        "--repository-root",
        str(repo_root),
        "--state-root",
        str(state_root),
        "--plan",
        str(repo_root / plan_rel),
        "--weights",
        selected_sha,
        "--json",
    ]
    assert "--weights" not in cmd_without
    assert env_with == expected_child_env
    assert env_without == expected_child_env
    assert dict(os.environ) == parent_before


def test_should_bootstrap_cold_batch1_through_real_compute_path_when_coordinator_unpinned(
    tmp_path: Path,
) -> None:
    # Given: a cold batch-1 fixture repo, real staged bundle, and unpinned coordinator environment.
    repo_root, _head, _sys_root, _blas = create_campaign_fixture_repo(tmp_path)
    plan_rel = write_plan(repo_root, input_count=1, step_count=4, batch_size=1)
    state_root = repo_root / "build/benchmark/run1"
    bundle_rel, weights_sha = _stage_cold_forward_bundle(repo_root, state_root, plan_rel)

    controls = require_object(reference_profile(repo_root)["controls"], "pinned controls")
    unpinned_env = dict(os.environ)
    for name, value in controls.items():
        if value is None:
            unpinned_env[name] = (
                "glibc.malloc.tcache_count=16" if name == "GLIBC_TUNABLES" else f"unpinned-{name}"
            )
        else:
            unpinned_env.pop(name, None)
    unpinned_env["KAMERTON_COORDINATOR_SENTINEL"] = "stay-unpinned"

    # When: an unpinned coordinator bootstraps and rechecks via build_forward_entry_from_bundle.
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _UNPINNED_COORDINATOR_SCRIPT,
            str(repo_root),
            str(state_root),
            bundle_rel,
            weights_sha,
        ],
        cwd=SOURCE_ROOT,
        env=unpinned_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )

    # Then: in-process fails, child bootstrap succeeds, and real recheck retains the sidecar check.
    assert completed.returncode == 0, completed.stderr or completed.stdout
    outcome = json.loads(completed.stdout)
    assert outcome == {
        "in_process_error": "BENCH_REFERENCE_PROFILE",
        "first_error_code": "BENCH_REFERENCE_NO_EVIDENCE",
        "executed": 1,
        "final_status": "failed",
        "final_error_code": "BENCH_REFERENCE_NOT_ASSESSED",
        "final_check": {
            "outcome": "not_assessed",
            "reason": "tolerance_no_evidence:unresolved_elementary_function_envelope",
            "compared_value_count": 2,
            "retained": True,
        },
        "answer_generated": True,
        "recheck_done": True,
        "record_kind": "reference_answers",
        "env_unchanged": True,
    }
    assert check_path(state_root / bundle_rel).is_file()
    written = stored_answer(repo_root, 0)
    assert isinstance(written.get("runtime_attestation"), dict)
    assert require_object(written["parameters"], "parameters")["sha256"] == weights_sha
