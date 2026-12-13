"""Focused host controls; no coverage suite or side-by-side collection runs."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest
from coverage import CoverageData
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_execution import coverage_execution_commands as commands
from kamerton_quality.coverage_execution import coverage_python_core as core
from kamerton_quality.coverage_execution import coverage_python_core_policy as policy
from kamerton_quality.registry_values import load_json_object

from tools.quality.tests.coverage_core.coverage_core_test_support import install_decision

SUITE = "python_coverage_run"
PREFIX = "canonical-reference/src/kamerton_canonical"
CLI_FAILURE = 7


@pytest.fixture(autouse=True)
def selected_decision(tmp_path: Path) -> None:
    install_decision(tmp_path)


def _record(expected: str = "SysMonitor", command_id: str = SUITE) -> dict[str, object]:
    return {
        "command_id": command_id,
        "expected_core": expected,
        "actual_core": expected,
        "status": "passed",
        "reason": "required_sysmonitor_fresh_floor",
        "source_root": policy.SUITES[command_id][0],
    }


def test_should_observe_actual_collector_when_real_cli_boundary_returns(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Given: an isolated CLI boundary stand-in; it does not execute a coverage suite.
    selected = _record()
    captured: list[list[str]] = []

    def module(name: str, *, run_name: str, alter_sys: bool) -> None:
        assert name == "pytest" and run_name == "__main__" and alter_sys is True
        captured.append(list(sys.argv))
        raise SystemExit(CLI_FAILURE)

    collector = SimpleNamespace(sys_info=lambda: [("core", "SysMonitor")])
    monkeypatch.setattr(core, "select_core", lambda *_args: selected)
    monkeypatch.setattr(core, "Coverage", SimpleNamespace(current=lambda: collector))
    monkeypatch.setattr(runpy, "run_module", module)
    original_argv = sys.argv
    # When: the existing coverage argument list is passed through the core adapter.
    code = core.run(SUITE, ["-m", "pytest", "unchanged-suite"])
    observed, remaining = core.observation(capsys.readouterr().err.encode(), SUITE)
    # Then: the fast collector is retained, no timid switch is added, and exit7 is unchanged.
    assert code == CLI_FAILURE and remaining == b""
    assert observed["actual_core"] == "SysMonitor"
    assert "--timid" not in captured[0]
    assert captured[0][-2:] == ["pytest", "unchanged-suite"]
    assert sys.argv is original_argv


@pytest.mark.parametrize(
    "actual",
    [
        pytest.param("CTracer", id="c-tracer"),
        pytest.param("PyTracer", id="python-tracer"),
        pytest.param(None, id="no-active-collector"),
    ],
)
def test_should_refuse_unexpected_actual_core_when_configuration_requested_fast(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    actual: str | None,
) -> None:
    # Given: a fast-core selection whose actual CLI collector is unexpectedly the C tracer.
    monkeypatch.setattr(core, "select_core", lambda *_args: _record())
    monkeypatch.setattr(
        core,
        "Coverage",
        SimpleNamespace(
            current=lambda: (
                None if actual is None else SimpleNamespace(sys_info=lambda: [("core", actual)])
            )
        ),
    )
    # When: the suite would otherwise report success.
    with pytest.raises(CoverageError, match=f"actually used {actual}"):
        core.run(SUITE, ["-m", "pytest"])
    # Then: the failure records the actual mismatching collector, not just requested flags.
    observed, _remaining = core.observation(capsys.readouterr().err.encode(), SUITE)
    assert observed["status"] == "failed" and observed["actual_core"] == actual


def _stub_active_collector(monkeypatch: pytest.MonkeyPatch, failure: BaseException) -> None:
    monkeypatch.setattr(core, "select_core", lambda *_args: _record())
    monkeypatch.setattr(
        core,
        "Coverage",
        SimpleNamespace(current=lambda: SimpleNamespace(sys_info=lambda: [("core", "SysMonitor")])),
    )

    def module(_name: str, *, run_name: str, alter_sys: bool) -> None:
        assert run_name == "__main__" and alter_sys
        raise failure

    monkeypatch.setattr(runpy, "run_module", module)


@pytest.mark.parametrize(
    ("exit_code", "expected"),
    [pytest.param(None, 0, id="implicit-success"), pytest.param("message", 1, id="text-exit")],
)
def test_should_preserve_suite_exit_when_active_collector_is_attested(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exit_code: str | None,
    expected: int,
) -> None:
    # Given: an active fast collector and a module that reports a non-integer SystemExit.
    _stub_active_collector(monkeypatch, SystemExit(exit_code))
    # When: the suite finishes and the wrapper retains its actual collector marker.
    result = core.run(SUITE, ["-m", "pytest"])
    observed, remaining = core.observation(capsys.readouterr().err.encode(), SUITE)
    # Then: exit semantics and diagnostics remain intact, with exactly one valid marker.
    assert result == expected and observed["actual_core"] == "SysMonitor"
    assert remaining == (b"message\n" if exit_code is not None else b"")


def test_should_propagate_suite_error_when_actual_collector_is_attested(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: an active fast collector and an unexpected module exception.
    _stub_active_collector(monkeypatch, RuntimeError("suite failed"))
    previous = sys.argv
    # When: the exception crosses the wrapper without becoming a successful suite exit.
    with pytest.raises(RuntimeError, match="suite failed"):
        core.run(SUITE, ["-m", "pytest"])
    # Then: argv is restored and the collector still has exactly one actual-core marker.
    observed, remaining = core.observation(capsys.readouterr().err.encode(), SUITE)
    assert sys.argv is previous and remaining == b""
    assert observed["actual_core"] == "SysMonitor"


def _combine_data(root: Path, environment: Mapping[str, str], data_file: Path) -> None:
    combined = subprocess.run(
        (
            sys.executable,
            "-m",
            "coverage",
            "combine",
            "--rcfile=spec/coverage/python.coveragerc",
            f"--data-file={data_file}",
        ),
        cwd=root,
        env=environment,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert combined.returncode == 0, combined.stdout + combined.stderr


@pytest.mark.parametrize(
    "passes", [pytest.param(True, id="passing-suite"), pytest.param(False, id="failing-suite")]
)
def test_should_measure_imports_when_standard_collector_precedes_repository_startup(
    tmp_path: Path, passes: bool
) -> None:
    # Given: the actual source roots and a tiny real pytest module with observable argv.
    root = Path(__file__).resolve().parents[4]
    test = tmp_path / "test_startup_probe.py"
    test.write_text(
        "import sys\nfrom pathlib import Path\n"
        "def test_should_keep_pytest_argv_when_imports_are_measured():\n"
        " assert Path(sys.argv[0]).name == '__main__.py'\n"
        " assert Path(sys.argv[0]).parent.name == 'pytest'\n"
        f" assert {passes!r}\n",
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        str(root / path)
        for path in ("tools/quality/src", "tools/test-harness/src", "canonical-reference/src")
    )
    common = ("-m", "pytest", "-p", "no:cacheprovider", "-q", str(test))
    old_data, new_data = tmp_path / "old.coverage", tmp_path / "new.coverage"
    prefix = (sys.executable, "-m", "coverage", "run", "--rcfile=spec/coverage/python.coveragerc")
    old_order = (
        "import sys;import kamerton_quality.coverage_execution.coverage_python_core;"
        "from coverage.cmdline import CoverageScript;"
        "raise SystemExit(CoverageScript().command_line(sys.argv[1:]))"
    )
    old = subprocess.run(
        (sys.executable, "-c", old_order, *prefix[3:], f"--data-file={old_data}", *common),
        cwd=root,
        env=environment,
        capture_output=True,
        timeout=30,
        check=False,
    )
    registered = (*prefix, f"--data-file={new_data}", *common)
    # When: real interpreter startup compares direct import order with wrapped startup.
    new = subprocess.run(
        core.wrapped_argv(root, SUITE, registered),
        cwd=root,
        env=environment,
        capture_output=True,
        timeout=30,
        check=False,
    )
    observed, remaining = core.observation(new.stderr, SUITE)
    # Then: both suite exits persist, warnings disappear, and real import-time lines are traced.
    expected = 0 if passes else 1
    assert old.returncode == new.returncode == expected, old.stderr + new.stderr
    assert b"already-imported" in old.stderr
    assert b"already-imported" not in remaining and remaining == b""
    assert observed["actual_core"] == "SysMonitor" and observed["status"] == "passed"
    for data_file in (old_data, new_data):
        _combine_data(root, environment, data_file)
    before, after = CoverageData(basename=str(old_data)), CoverageData(basename=str(new_data))
    before.read()
    after.read()
    for relative, lines in (
        ("tools/quality/src/kamerton_quality/__init__.py", {3, 4}),
        ("tools/test-harness/src/kamerton_smoke/process.py", {5, 6}),
    ):
        assert not lines & set(before.lines(relative) or ())
        assert lines <= set(after.lines(relative) or ())
    print(
        json.dumps(
            {
                "old_warning_count": old.stderr.count(b"CoverageWarning:"),
                "new_warning_count": remaining.count(b"CoverageWarning:"),
                "suite_exit": expected,
                "core": observed["actual_core"],
                "import_path": relative,
                "old_import_lines": sorted(lines & set(before.lines(relative) or ())),
                "new_import_lines": sorted(lines & set(after.lines(relative) or ())),
            }
        )
    )


@pytest.mark.parametrize(
    "command_id",
    tuple(policy.SUITES),
    ids=("canonical", "harness", "quality", "triton", "jax", "iree"),
)
def test_should_require_fast_core_when_actual_registered_suites_have_no_margin_basis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command_id: str
) -> None:
    # Given: actual suite bindings, with no initial shared component minima.
    assert json.loads((tmp_path / "spec/quality-gates.json").read_bytes()) == {
        "shared_component_minimums": {}
    }

    def current_policy_only(path: Path) -> Mapping[str, object]:
        assert path == tmp_path / "spec/decisions/COV-001.json"
        return load_json_object(path)

    monkeypatch.setattr(policy, "load_json_object", current_policy_only)
    # When: each actual registered suite selects its collector from current policy alone.
    selected = policy.select_core(tmp_path, command_id)
    # Then: SysMonitor is mandatory and no prior counts are represented as a fresh floor.
    assert selected["expected_core"] == "SysMonitor"
    assert selected["source_root"] == policy.suite_spec(tmp_path, command_id)
    assert set(selected) == {"command_id", "expected_core", "source_root", "reason"}
    assert "minimum_basis_points" not in selected
    assert "retained_report" not in selected
    assert "covered_units" not in selected and "total_units" not in selected


@pytest.mark.parametrize(
    "stderr",
    [
        pytest.param(b"", id="missing"),
        pytest.param((core.MARKER + "{}\n").encode() * 2, id="duplicate"),
    ],
)
def test_should_refuse_attestation_when_actual_core_record_is_absent_or_duplicated(
    stderr: bytes,
) -> None:
    # Given: no collector attestation, or multiple ambiguous attestations.
    # When: the real marker parser counts retained collector attestations.
    # Then: neither absent nor ambiguous child observations are accepted as proof.
    with pytest.raises(CoverageError, match="not recorded once"):
        core.observation(stderr, SUITE)


@pytest.mark.parametrize(
    "command_id",
    [
        pytest.param("python_coverage_run", id="canonical"),
        pytest.param("python_harness_coverage_run", id="harness"),
        pytest.param("python_quality_coverage_run", id="quality"),
        pytest.param("python_triton_coverage_run", id="triton"),
        pytest.param("python_jax_coverage_run", id="jax"),
        pytest.param("python_iree_coverage_run", id="iree"),
    ],
)
def test_should_retain_actual_core_when_launcher_wraps_registered_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command_id: str,
) -> None:
    # Given: an activated policy and the original registered run argv.
    decision = tmp_path / "spec/decisions/COV-001.json"
    decision.parent.mkdir(parents=True, exist_ok=True)
    decision.write_text(
        json.dumps(
            {
                "execution": {
                    "python_coverage_core": {
                        "default_core": "sys.monitoring",
                        "actual_core_required": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    argv = (
        ".venv/bin/python",
        "-m",
        "coverage",
        "run",
        *(("--append",) if command_id != SUITE else ()),
        "--rcfile=spec/coverage/python.coveragerc",
        "-m",
        "pytest",
        "original",
    )
    state = commands._RunState(tmp_path, commands.default_coverage_paths(tmp_path), {}, False)
    actual: list[tuple[str, ...]] = []

    def launch(args: tuple[str, ...], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        actual.append(args)
        return subprocess.CompletedProcess(
            args,
            0,
            stderr=(core.MARKER + json.dumps(_record(command_id=command_id)) + "\n").encode(),
        )

    monkeypatch.setattr(core, "run_child", lambda args, *_args, **_kwargs: launch(args))
    # When: the ordinary launcher executes its wrapped child and consumes its core record.
    returned, code = commands.launch_standard_command(state, {"id": command_id}, argv)
    # Then: scope/receipt argv stay original and actual-core evidence is available to retention.
    assert returned == argv and code == 0
    target = argv.index("-m", 4)
    assert actual[0][:target] == argv[:target]
    assert actual[0][target : target + 3] == (
        "-m",
        "kamerton_quality.coverage_execution.coverage_python_core",
        command_id,
    )
    assert actual[0][target + 3 :] == argv[target:]
    assert state.python_core_observations[command_id]["actual_core"] == "SysMonitor"
