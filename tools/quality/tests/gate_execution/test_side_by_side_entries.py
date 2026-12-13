"""Every side-by-side entry point validates its lane setting first and keeps per-command logs."""

from __future__ import annotations

import argparse
import threading
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest
from kamerton_build import execution, native_rows
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import cli, gate_execution, resource_classification
from kamerton_quality.coverage_execution import coverage_execution, coverage_execution_commands
from kamerton_quality.coverage_execution import coverage_execution_parallel as parallel
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets
from kamerton_quality.language_verification import quick_checks, release, workflow

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository

_DUPLICATION = (".venv/bin/python", "-m", "kamerton_quality.duplication", "--min-tokens", "75")
_USAGE = 2


def _component(
    identifier: str, path: str, **gates: tuple[tuple[str, ...], ...]
) -> QualityComponent:
    return QualityComponent(
        identifier, "interpreted", Path(path), gates, SourceBudgets(450, 80, 300, 10)
    )


def _refuse(*_args: object, **_kwargs: object) -> NoReturn:
    pytest.fail("work started before the lane setting was validated")


def test_should_launch_nothing_when_the_lane_setting_is_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an out-of-range setting and rows that include the shared duplication scan.
    monkeypatch.setenv(resource_classification.SIDE_BY_SIDE_SETTING, "17")
    components = (
        _component("canonical_reference", "canonical-reference", duplication=(_DUPLICATION,)),
        _component("quality_tools", "tools/quality", format=(("format",),)),
    )
    launched: list[str] = []

    def execute(row: gate_execution.GateRow) -> Mapping[str, object]:
        launched.append(row.gate)
        return {"observed_exit": 0}

    # When: the family executor is asked to run them.
    with pytest.raises(ValueError, match="whole number from 1 to 16"):
        gate_execution.run_families(components, execute)
    # Then: the refusal came before any row, the duplication scan included.
    assert launched == []


@pytest.mark.parametrize(
    "entry",
    (
        pytest.param("workflow", id="development"),
        pytest.param("check", id="check"),
        pytest.param("release", id="release"),
        pytest.param("coverage", id="coverage-execute"),
    ),
)
def test_should_refuse_before_any_check_when_an_entry_point_reads_an_invalid_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    # Given: an invalid setting and seams that fail if quick or source checks start.
    monkeypatch.setenv(resource_classification.SIDE_BY_SIDE_SETTING, "0")
    monkeypatch.setattr(quick_checks, "run", _refuse)
    monkeypatch.setattr(cli, "run_source_tree_checks", _refuse)
    # When: the development workflow or the plain check starts.
    monkeypatch.setattr(coverage_execution, "run_execute", _refuse)
    arguments = argparse.Namespace(
        repository_root=tmp_path, require_complete=False, comparison_ref="base"
    )
    with pytest.raises(ValueError, match="whole number from 1 to 16"):
        if entry == "workflow":
            workflow.run(tmp_path, "base", None, tmp_path / "build/attempt")
        elif entry == "release":
            release.run(tmp_path, _refuse, tmp_path / "build/release")
        elif entry == "coverage":
            cli._run_execute(arguments)
        else:
            cli._execute_check(arguments)
    # Then: nothing was prepared either.
    assert not (tmp_path / "build").exists()


def test_should_refuse_native_gates_with_a_usage_error_when_the_setting_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an invalid setting and a front door whose tool checks fail if they start.
    registry = repository(tmp_path)
    monkeypatch.setenv(resource_classification.SIDE_BY_SIDE_SETTING, "+3")
    monkeypatch.setattr(execution, "require_tools", _refuse)
    # When: native gates are requested.
    with pytest.raises(BuildError, match="whole number from 1 to 16") as refusal:
        execution.native(registry, registry.select(None, "rust_educational"), "test", None)
    # Then: it is invalid input, refused before any tool or gate launches.
    assert refusal.value.code == _USAGE


def test_should_keep_the_lane_setting_when_the_front_door_reenters_its_quality_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a caller that lowers the lane count.
    monkeypatch.setenv(resource_classification.SIDE_BY_SIDE_SETTING, "1")
    # When: the front door builds the re-entered child's environment.
    child = execution.environment(root=tmp_path)
    # Then: the setting reaches the quality host instead of falling back to sixteen.
    assert child[resource_classification.SIDE_BY_SIDE_SETTING] == "1"


def test_should_report_native_rows_in_registry_order_when_they_finish_in_reverse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: three independent families where the first row finishes only after the last.
    policy = tmp_path / "spec/development-verification.json"
    policy.parent.mkdir()
    policy.write_bytes((ROOT / "spec/development-verification.json").read_bytes())
    monkeypatch.setattr(resource_classification, "worker_count", lambda: 3)
    components = [
        _component(f"engine_{name}", f"src/{name}", lint=(("lint", name),)) for name in "abc"
    ]
    finished: list[str] = []
    c_done = threading.Event()
    b_done = threading.Event()

    def run_logged(
        _root: Path, command: list[str], _inputs: object, log_stem: Path, _lease: object = None
    ) -> int:
        assert log_stem.parent == tmp_path / "logs"
        if command[-1] == "b":
            assert c_done.wait(5)
        elif command[-1] == "a":
            assert b_done.wait(5)
        finished.append(command[-1])
        if command[-1] == "c":
            c_done.set()
        elif command[-1] == "b":
            b_done.set()
        return 0

    monkeypatch.setattr(native_rows, "run_logged", run_logged)
    registry = cast(Registry, SimpleNamespace(root=tmp_path))
    # When: the front door runs them side by side.
    passed, commands = native_rows.run_rows(
        registry, components, execution.NativeOptions(), {}, tmp_path / "logs"
    )
    # Then: completion order differs, but the report follows the registry.
    assert passed and finished == ["c", "b", "a"]
    assert [row["argv"][-1] for row in commands] == ["a", "b", "c"]


@pytest.mark.parametrize(
    "release", (pytest.param(True, id="release"), pytest.param(False, id="check"))
)
def test_should_place_check_logs_by_entry_when_registered_gates_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], release: bool
) -> None:
    # Given: a release with its fresh report folder, or a plain check.
    arguments = argparse.Namespace(release_output=Path("build/release") if release else None)
    if release:
        (tmp_path / "build/release").mkdir(parents=True)
    # When: the check chooses where its per-command logs go.
    logs = cli._check_logs(tmp_path, arguments)
    # Then: release keeps them with its report; a check gets a fresh folder; both are announced.
    if release:
        assert logs == tmp_path / "build/release/command-logs"
    else:
        assert logs.parent == tmp_path / "build/quality/command-logs"
        assert logs.name.startswith("check-")
    assert logs.is_dir() and capsys.readouterr().err == f"per-command logs: {logs}\n"


@pytest.mark.parametrize(
    "folder", (pytest.param("named", id="named-folder"), pytest.param(None, id="fresh-folder"))
)
def test_should_give_each_collector_command_its_own_log_stem_when_commands_run_side_by_side(
    tmp_path: Path, folder: str | None
) -> None:
    # Given: two independent collector commands and a launch seam that records their stems.
    state = coverage_execution._RunState(
        tmp_path, coverage_execution.default_coverage_paths(tmp_path), {}, False
    )
    commands: list[Mapping[str, object]] = [
        {"id": identifier, "argv": [identifier], "expected_exit": 0}
        for identifier in ("cpp_coverage_build", "cpp_kokkos_coverage_build")
    ]
    stems: list[Path | None] = []

    def launch(
        current: coverage_execution._RunState, command: Mapping[str, object]
    ) -> tuple[tuple[str, ...], int]:
        stems.append(coverage_execution_commands.command_log_stem(current, command))
        return (str(command["id"]),), 0

    callbacks = parallel.Callbacks(lambda *_: None, launch, lambda *_: None, lambda *_: None)
    named = None if folder is None else tmp_path / folder
    # When: the collector runs them side by side.
    errors = parallel.collect_independent_commands(
        state, commands, callbacks=callbacks, log_directory=named
    )
    # Then: each command logs under one folder, which is cleared once the collection ends.
    (directory,) = {stem.parent for stem in stems if stem is not None}
    assert not errors and sorted(stem.name for stem in stems if stem) == sorted(
        str(command["id"]) for command in commands
    )
    assert directory == named or directory.parent == tmp_path / "build/quality/command-logs"
    assert state.log_directory is None
