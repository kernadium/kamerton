"""Fail-fast contracts across gate scheduling, parallel coverage and language verification."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_quality import (
    cli as quality_cli,
)
from kamerton_quality import (
    execution_cancellation,
    execution_resources,
    fail_fast,
    gate_execution,
    gate_registry,
    resource_classification,
)
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.coverage_execution import coverage_execution_parallel as parallel
from kamerton_quality.development.development_runtime import RuntimeIdentity
from kamerton_quality.language_verification import (
    capture,
    model,
    quick_checks,
    release,
    results,
    session,
    state,
    workflow,
)

from tools.quality.tests.build_frontdoor.fail_fast.fail_fast_test_support import (
    CHILD_HOLD_SECONDS,
    EXPECTED_TREE_PIDS,
    cleanup_pids,
    component,
    run_bounded,
    running,
    setup_release_context,
    slow_tree_command,
    stub_workflow_execute,
    wait_then_fail_command,
)
from tools.quality.tests.build_frontdoor.gpu_authority_support import PATIENCE_SECONDS
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

pytestmark = pytest.mark.timing

_RUNTIME = RuntimeIdentity("sha256:" + "1" * 64, {"python": "fixture"}, "kernel", "driver")
_EXIT_A = 7
_EXIT_B = 9
_EXPECTED_ORDINARY_ROWS = 2


@pytest.mark.parametrize(
    ("fail_fast_mode", "expected_launched"),
    (
        pytest.param(False, ["dup", "first", "second"], id="default-continues"),
        pytest.param(True, ["dup"], id="fail-fast-stops-before-families"),
    ),
)
def test_should_skip_family_workers_when_duplication_fails_under_fail_fast(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail_fast_mode: bool,
    expected_launched: list[str],
) -> None:
    # Given: A failing duplication gate and two family rows.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    components = (
        component(
            "canonical_reference",
            "canonical-reference",
            duplication=(("dup",),),
            format=(("first",),),
        ),
        component("quality_tools", "tools/quality", format=(("second",),)),
    )
    launched: list[str] = []

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        launched.append(row.argv[0])
        return {"observed_exit": 1 if row.argv == ("dup",) else 0}

    # When: The family scheduler runs with or without fail_fast.
    passed = gate_execution.run_families(components, execute, fail_fast=fail_fast_mode)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    # Then: Under fail_fast, no family row launches and unrun rows report stopped_fail_fast.
    assert not passed
    assert sorted(launched) == sorted(expected_launched)
    if fail_fast_mode:
        assert rows[0]["observed_exit"] == 1
        assert all(row.get("disposition") == gate_execution.STOPPED_FAIL_FAST for row in rows[1:])


def test_should_unblock_harness_waiter_when_dotnet_builds_aborts_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Three parallel workers: a blocked .NET build row, a smoke_harness waiter blocked on it,
    # and a failing third family.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 3)
    components = (
        component("dotnet_educational", "src/dotnet", build=(("build-educational",),)),
        component("quality_tools", "tools/quality", format=(("fail-now",),)),
        component("smoke_harness", "tools/test-harness", test=(("harness-test",),)),
    )
    dotnet_started = threading.Event()
    unblocked_without_dotnet = threading.Event()
    launched: list[str] = []

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        launched.append(row.argv[0])
        if row.argv == ("build-educational",):
            dotnet_started.set()
            # Remain blocked until the abort path has already fired; a no-op abort() deadlocks.
            assert unblocked_without_dotnet.wait(timeout=PATIENCE_SECONDS)
            return {"observed_exit": 0}
        assert dotnet_started.wait(timeout=PATIENCE_SECONDS)
        return {"observed_exit": 1}

    original_abort = gate_execution._DotnetBuilds.abort

    def observed_abort(self: gate_execution._DotnetBuilds) -> None:
        original_abort(self)
        if self.finished.is_set():
            unblocked_without_dotnet.set()

    monkeypatch.setattr(gate_execution._DotnetBuilds, "abort", observed_abort)
    # When: The scheduler executes under fail_fast.
    passed = gate_execution.run_families(components, execute, fail_fast=True)
    # Then: _DotnetBuilds.abort() immediately unblocked the waiter and harness tests never ran.
    assert not passed
    assert unblocked_without_dotnet.is_set()
    assert "harness-test" not in launched


def test_should_preserve_near_simultaneous_failure_codes_and_omit_exit_when_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Two real rows that both exit independently with distinct non-zero codes (7 and 9)
    # and synchronize right after their processes exit, plus a queued row refused before launch.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    shell = str(fixture_executable("sh"))
    components = (
        component(
            "canonical_reference",
            "canonical-reference",
            format=((shell, "-c", f"exit {_EXIT_A}"), (shell, "-c", "exit 0")),
        ),
        component("quality_tools", "tools/quality", format=((shell, "-c", f"exit {_EXIT_B}"),)),
    )
    original_forwarded = execution_resources.run_forwarded
    exited = threading.Barrier(2, timeout=PATIENCE_SECONDS)

    def synced_forwarded(
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        log_stem: Path | None = None,
        route: execution_resources.StreamRoute | None = None,
    ) -> int:
        code = original_forwarded(argv, cwd=cwd, env=env, log_stem=log_stem, route=route)
        exited.wait()
        return code

    monkeypatch.setattr(gate_registry, "run_forwarded", synced_forwarded)
    seen: dict[tuple[str, int], Mapping[str, object]] = {}
    logs = execution_resources.fresh_log_directory(tmp_path, "ff-near-sim")
    recording = gate_registry.GateRecording(
        logs,
        observe=lambda row, obs: seen.__setitem__((row.component.component_id, row.index), obs),
        fail_fast=True,
    )
    # When: Both failing rows exit near-simultaneously under fail_fast.
    passed = gate_registry.run_registered_gates(
        tmp_path, components, comparison_ref="main", recording=recording
    )
    # Then: Neither independent failure is mislabelled stopped_fail_fast or given exit 143, and
    # the unlaunched row reports disposition=stopped_fail_fast with no observed_exit=143.
    assert not passed
    obs_a = seen[("canonical_reference", 0)]
    obs_b = seen[("quality_tools", 0)]
    obs_queued = seen[("canonical_reference", 1)]
    assert obs_a["observed_exit"] == _EXIT_A
    assert obs_a.get("disposition") != fail_fast.STOPPED_FAIL_FAST
    assert obs_b["observed_exit"] == _EXIT_B
    assert obs_b.get("disposition") != fail_fast.STOPPED_FAIL_FAST
    assert obs_queued.get("disposition") == fail_fast.STOPPED_FAIL_FAST
    assert obs_queued.get("observed_exit") is None


def test_should_terminate_running_coverage_process_when_sibling_fails_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: A real slow coverage subprocess with same-group + setsid helpers, a concurrent
    # failing coverage command, and a third queued command that must never launch.
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 2)
    shell = str(fixture_executable("sh"))
    pid_file = tmp_path / "cov-pids"
    escaped_file = tmp_path / "cov-escaped"
    slow_argv = list(slow_tree_command(pid_file, escaped_file))
    fail_argv = list(wait_then_fail_command(pid_file, exit_code=_EXIT_A))
    commands = (
        {"id": "python_coverage_run", "argv": slow_argv, "expected_exit": 0},
        {"id": "cpp_coverage_build", "argv": fail_argv, "expected_exit": 0},
        {"id": "coverage_verify", "argv": [shell, "-c", "exit 0"], "expected_exit": 0},
    )
    run_state = coverage_execution._RunState(
        tmp_path, coverage_execution.default_coverage_paths(tmp_path), {}, False, fail_fast=True
    )
    launched: list[str] = []

    def launch(_state: object, command: Mapping[str, object]) -> parallel.LaunchResult:
        identifier = str(command["id"])
        launched.append(identifier)
        argv = tuple(cast(list[str], command["argv"]))
        route = execution_resources.StreamRoute(time_limit_seconds=CHILD_HOLD_SECONDS)
        code = execution_resources.run_forwarded(
            argv, cwd=tmp_path, env={"PATH": os.environ["PATH"]}, route=route
        )
        return argv, code

    def finish(_state: object, command: Mapping[str, object], exit_code: int, _final: bool) -> None:
        if exit_code != 0:
            raise ValueError(f"{command['id']} exited {exit_code}")

    callbacks = parallel.Callbacks(lambda *_args: None, launch, finish, lambda *_args: None)
    # When: Independent coverage commands execute under fail_fast.
    began = time.monotonic()
    try:
        errors = run_bounded(
            lambda: parallel.collect_independent_commands(run_state, commands, callbacks=callbacks),
            timeout_seconds=PATIENCE_SECONDS,
        )
        stderr = capfd.readouterr().err
        # Then: The causal error is returned promptly, all descendants of the slow child are dead,
        # the queued command never launched, and stopped coverage commands write a log line.
        assert time.monotonic() - began < PATIENCE_SECONDS
        assert [str(error) for error in errors] == ["cpp_coverage_build exited 7"]
        assert "coverage_verify" not in launched
        pids = [int(word) for word in pid_file.read_text(encoding="ascii").split()]
        assert len(pids) == EXPECTED_TREE_PIDS
        assert all(not running(pid) for pid in pids)
        by_id = {row["id"]: row for row in run_state.observations}
        assert by_id["coverage_verify"]["disposition"] == gate_execution.STOPPED_FAIL_FAST
        assert by_id["coverage_verify"].get("observed_exit") is None
        assert "coverage command stopped (--fail-fast): coverage_verify" in stderr
        assert "coverage command stopped (--fail-fast): python_coverage_run" in stderr
    finally:
        cleanup_pids(pid_file, escaped_file)


def test_should_cancel_dotnet_coverage_capture_command_when_cancellation_trips(
    tmp_path: Path,
) -> None:
    # Given: An active RunCancellation and a slow dotnet capture_command process tree.
    pid_file = tmp_path / "dn-cov-pids"
    escaped_file = tmp_path / "dn-cov-escaped"
    slow = slow_tree_command(pid_file, escaped_file)
    cancel = execution_cancellation.RunCancellation()
    result: list[int] = []

    def run_capture() -> None:
        with execution_cancellation.using_cancellation(cancel):
            code = coverage_dotnet_build.capture_command(
                tmp_path,
                {"id": "dotnet_build_release", "argv": list(slow)},
                {"PATH": os.environ["PATH"]},
                slow,
            )
            result.append(code)

    # When: The capture starts and cancellation fires while it is running.
    worker = threading.Thread(target=run_capture, daemon=True)
    worker.start()
    try:
        deadline = time.monotonic() + PATIENCE_SECONDS
        while not (pid_file.exists() and pid_file.stat().st_size > 0):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        began = time.monotonic()
        cancel.trigger()
        worker.join(timeout=PATIENCE_SECONDS)
        # Then: capture_command stops promptly and reaps all descendants.
        assert not worker.is_alive()
        assert time.monotonic() - began < PATIENCE_SECONDS
        assert result and result[0] != 0
        pids = [int(word) for word in pid_file.read_text(encoding="ascii").split()]
        assert len(pids) == EXPECTED_TREE_PIDS
        assert all(not running(pid) for pid in pids)
    finally:
        cancel.trigger()
        worker.join(timeout=PATIENCE_SECONDS)
        cleanup_pids(pid_file, escaped_file)


@pytest.mark.parametrize(
    ("fail_fast_mode", "expected_languages"),
    (
        pytest.param(False, ["python", "mojo"], id="default-runs-all-languages"),
        pytest.param(True, ["python"], id="fail-fast-stops-after-first-failing-language"),
    ),
)
def test_should_stop_language_loop_and_report_summary_when_fail_fast_is_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_fast_mode: bool,
    expected_languages: list[str],
) -> None:
    # Given: Two languages where the first fails and the second would run in default mode.
    native = cast(
        coverage_execution._RunState,
        SimpleNamespace(root=tmp_path, paths=object(), journal_started=False),
    )
    current = session.Session(
        native, _RUNTIME, {}, (), tmp_path / "build/attempt", (), fail_fast=fail_fast_mode
    )
    current.attempt.mkdir(parents=True)
    ordered = model.languages(
        (
            component("python_triton", "src/python/triton", test=(("test",),)),
            component("mojo", "src/mojo", test=(("test",),)),
        )
    )
    document: dict[str, object] = {"quick_globals": ({"check_id": "format", "status": "passed"},)}
    seen: list[str] = []

    def collect(
        language: model.Language, _current: session.Session, _comparison: str
    ) -> results.Collected:
        seen.append(language.language_id)
        return results.Collected(
            language, tmp_path, language.language_id != "python", None, (), _RUNTIME
        )

    stub_workflow_execute(monkeypatch, _RUNTIME, collect)
    # When: Language verification executes with or without fail_fast.
    status = workflow._execute(current, ordered, "base", None, document)
    # Then: Only fail_fast stops after python, marks mojo stopped_fail_fast, and records summary.
    assert status == 1 and document["status"] == "failed"
    assert seen == expected_languages
    languages = cast(dict[str, Mapping[str, object]], document["languages"])
    if fail_fast_mode:
        assert languages["mojo"]["disposition"] == gate_execution.STOPPED_FAIL_FAST
        assert document["stopped_early"] is True
        assert document["summary"] == "stopped early after python; 1 rows not run"
    else:
        assert languages["mojo"]["status"] == "passed"
        assert "stopped_early" not in document


def test_should_write_stopped_rows_to_ordinary_log_when_approved_collector_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A language with approved duplicate tests whose collector fails under --fail-fast.
    native = cast(
        coverage_execution._RunState,
        SimpleNamespace(root=tmp_path, paths=object(), journal_started=False),
    )
    attempt = tmp_path / "build/attempt"
    language_dir = attempt / "python"
    language_dir.mkdir(parents=True)
    current = session.Session(native, _RUNTIME, {}, (), attempt, (), fail_fast=True)
    language = model.Language(
        "python",
        (component("python_triton", "src/python/triton", format=(("fmt",),), test=(("tst",),)),),
    )
    monkeypatch.setattr(
        capture, "approved_tests", lambda *_args, **_kwargs: {("python_triton", 0): "cov"}
    )
    monkeypatch.setattr(capture, "reuse_context", lambda *_args: {})
    monkeypatch.setattr(
        capture, "run_part", lambda *_args, **_kwargs: (None, ("collector failed",))
    )
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    monkeypatch.setattr(state, "ordinary_components", lambda comps, **_kwargs: comps)
    # When: _collect_steps stops after the failing collector under fail_fast.
    errors: list[str] = []
    ordinary_passed, part = workflow._collect_steps(language, current, "base", language_dir, errors)
    rows = [
        json.loads(line)
        for line in (language_dir / "ordinary.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    # Then: ordinary.jsonl is non-empty and records every skipped ordinary row as stopped_fail_fast.
    assert not ordinary_passed and part is None
    assert len(rows) == _EXPECTED_ORDINARY_ROWS
    assert all(
        row["status"] == "unavailable" and row["disposition"] == fail_fast.STOPPED_FAIL_FAST
        for row in rows
    )


def test_should_keep_unrun_quick_globals_and_release_summary_when_checks_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Failing format quick-global plus failing release coverage.
    called_globals: list[str] = []

    def fail_format(*_args: object, **_kwargs: object) -> int:
        called_globals.append("format")
        return 1

    def pass_source(*_args: object) -> bool:
        called_globals.append("source")
        return True

    def fail_coverage(_root: Path, *, preflight: object, **_kwargs: object) -> int:
        assert callable(preflight)
        preflight("source_runtime_admitted")
        return 1

    monkeypatch.setattr(quick_checks, "run_forwarded", fail_format)
    monkeypatch.setattr(gate_registry, "run_source_tree_checks", pass_source)
    setup_release_context(monkeypatch)
    monkeypatch.setattr(coverage_execution, "_run_execute_locked", fail_coverage)
    ordinary_called: list[str] = []

    def run_ordinary(_covered: object) -> bool:
        ordinary_called.append("ordinary")
        return True

    # When: Quick globals and release verification execute with fail_fast=True.
    quick_rows = quick_checks.run(tmp_path, "base", (), fail_fast=True)
    release_out = tmp_path / "build/release-ff"
    release_status = release.run(tmp_path, run_ordinary, release_out, fail_fast=True)
    # Then: Unrun quick globals are recorded stopped_fail_fast (not dropped) and release
    # report.json contains the top-level early-stop summary.
    by_check = {row["check_id"]: row for row in quick_rows}
    assert called_globals == ["format"]
    assert by_check["format"]["status"] == "failed"
    for skipped_id in (
        "source",
        "architecture",
        "dependency_inventory",
        "dependency_document",
        "duplication",
    ):
        assert by_check[skipped_id]["disposition"] == fail_fast.STOPPED_FAIL_FAST
    assert release_status == 1
    assert ordinary_called == []
    report = gate_registry.load_json_object(release_out / "report.json")
    ordinary = cast(Mapping[str, object], report["ordinary"])
    assert ordinary["status"] == "unavailable"
    assert ordinary["disposition"] == gate_execution.STOPPED_FAIL_FAST
    assert report["stopped_early"] is True
    assert str(report["summary"]).startswith("stopped early after coverage; ")


def test_should_skip_languages_and_write_summary_when_quick_global_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A passing admission session and a failing quick-global format check.
    components = (
        component("python_triton", "src/python/triton", test=(("test",),)),
        component("mojo", "src/mojo", test=(("test",),)),
    )
    monkeypatch.setattr(gate_registry, "validate_quality_registry", lambda *_args: components)
    native = cast(
        coverage_execution._RunState,
        SimpleNamespace(root=tmp_path, paths=object(), journal_started=False),
    )
    attempt = tmp_path / "build/dev-ff"
    admitted = session.Session(native, _RUNTIME, {}, (), attempt, ())
    monkeypatch.setattr(session, "admit", lambda *_args: admitted)
    monkeypatch.setattr(session, "require_unchanged", lambda *_args: _RUNTIME)
    monkeypatch.setattr(
        session, "finish_owned_round", lambda *_args, **_kwargs: {"status": "not_started"}
    )
    monkeypatch.setattr(
        quick_checks,
        "run",
        lambda *_args, **_kwargs: (
            {"check_id": "format", "status": "failed"},
            {
                "check_id": "source",
                "status": "unavailable",
                "disposition": fail_fast.STOPPED_FAIL_FAST,
            },
        ),
    )
    monkeypatch.setattr(
        session, "prepare", lambda *_args: pytest.fail("language preparation bypassed fail-fast")
    )
    # When: workflow.run executes under fail_fast=True.
    status = workflow.run(tmp_path, "base", None, attempt, fail_fast=True)
    report = gate_registry.load_json_object(attempt / "report.json")
    # Then: No language starts; report records stopped_fail_fast languages and top-level summary.
    assert status == 1 and report["status"] == "failed"
    assert report["stopped_early"] is True
    assert report["summary"] == "stopped early after quick_global:format; 3 rows not run"
    languages = cast(dict[str, Mapping[str, object]], report["languages"])
    assert set(languages) == {"python", "mojo"}
    assert all(
        row["status"] == "unavailable" and row["disposition"] == gate_execution.STOPPED_FAIL_FAST
        for row in languages.values()
    )


def test_should_omit_executed_banner_and_print_early_stop_when_quality_cli_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: A failing source check under `kamerton_quality check --fail-fast`.
    components = (component("quality_tools", "tools/quality", format=(("f",),), lint=(("l",),)),)
    monkeypatch.setattr(quality_cli, "validate_quality_registry", lambda *_args: components)
    monkeypatch.setattr(quality_cli, "load_engine_ids", lambda *_args: ())
    monkeypatch.setattr(quality_cli, "run_source_tree_checks", lambda *_args: False)
    args = argparse.Namespace(
        repository_root=tmp_path,
        require_complete=False,
        comparison_ref="main",
        development=False,
        fail_fast=True,
    )
    # When: _run_check runs with fail_fast=True.
    code = quality_cli._run_check(args)
    captured = capsys.readouterr()
    # Then: Stdout does not print "quality registry executed", and stderr prints early-stop summary.
    assert code == 1
    assert "quality registry executed" not in captured.out
    assert "stopped early after source_tree_checks; 2 rows not run" in captured.err
