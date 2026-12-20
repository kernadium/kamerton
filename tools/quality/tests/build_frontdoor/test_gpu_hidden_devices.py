"""A command not marked as GPU work runs with the GPU hidden; the no-GPU mode hides it for all."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_build import (
    changed_components,
    execution,
    gpu_authority,
    native_rows,
    process_environment,
)
from kamerton_build.registry import Registry
from kamerton_quality import gate_execution
from kamerton_quality.coverage_rust import coverage_rust_environment
from kamerton_quality.gate_registry import QualityComponent, SourceBudgets

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

# A stand-in for a command that really needs a GPU: it exits 3 when no device is visible.
_NEEDS_DEVICE: tuple[str, ...] = (
    sys.executable,
    "-c",
    "import os, sys; sys.exit(0 if os.environ.get('HIP_VISIBLE_DEVICES') != '' else 3)",
)
_COMPONENT = "fixture_component"
_DEVICE_VARIABLES = tuple(gpu_authority.HIDDEN_DEVICES)


@pytest.mark.parametrize(
    "visibility",
    [
        pytest.param("", id="hidden"),
        pytest.param("2", id="restricted"),
        pytest.param(None, id="unset"),
    ],
)
def test_should_preserve_device_visibility_when_a_native_command_reenters_the_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visibility: str | None
) -> None:
    # Given: the visibility boundary inherited by a native compiler/runner adapter.
    for name in _DEVICE_VARIABLES:
        if visibility is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, visibility)
    probe = (
        "import json, os; "
        f"print(json.dumps({{name: os.environ.get(name) for name in {_DEVICE_VARIABLES!r}}}))"
    )
    adapter = (
        "import sys; from pathlib import Path; "
        "from kamerton_build.execution import run_command; "
        f"raise SystemExit(run_command(Path.cwd(), [sys.executable, '-c', {probe!r}], "
        "output=sys.stdout.buffer))"
    )
    output_path = tmp_path / "visibility.json"
    # When: the real executor sanitizes the environment in both child and grandchild.
    with output_path.open("wb") as output:
        prefix = [
            str(fixture_executable("env")),
            *[part for name in _DEVICE_VARIABLES for part in ("-u", name)],
        ]
        status = execution.run_command(
            ROOT, [*prefix, sys.executable, "-c", adapter], output=output
        )
    # Then: an empty or restricted device set never becomes an unrestricted default.
    assert status == 0
    assert json.loads(output_path.read_text()) == dict.fromkeys(_DEVICE_VARIABLES, visibility)


class _RecordingAuthority:
    """Takes the place of the lock: records each job that holds it, as the real one does."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self.jobs: list[gpu_authority.Job] = []

    def run(self, job: gpu_authority.Job, command: Callable[[object], int]) -> int:
        if job.scope != gpu_authority.FREE:
            self.jobs.append(job)
        return command(None)


def _component() -> QualityComponent:
    return QualityComponent(
        _COMPONENT,
        "interpreted",
        Path(_COMPONENT),
        {"test": (_NEEDS_DEVICE,)},
        SourceBudgets(450, 80, 300, 10),
    )


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: execution.NativeOptions,
) -> tuple[bool, list[dict[str, object]]]:
    """Run the one fixture command through the real row runner, with a real child process."""
    registry = repository(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    for name in _DEVICE_VARIABLES:
        monkeypatch.delenv(name, raising=False)

    def run_child(
        _root: Path, command: list[str], inputs: dict[str, str], _stem: Path, _lease: object = None
    ) -> int:
        return subprocess.run(command, env={**os.environ, **inputs}, check=False).returncode

    monkeypatch.setattr(native_rows, "run_logged", run_child)
    return native_rows.run_rows(registry, [_component()], options, {}, logs)


@pytest.mark.parametrize(
    "nested", [pytest.param(False, id="single-env"), pytest.param(True, id="nested-env")]
)
@pytest.mark.parametrize(
    "cleanup",
    [
        pytest.param("unset", id="unset"),
        pytest.param("clear", id="clear"),
        pytest.param("terminator-assignment", id="terminator-assignment"),
        pytest.param("change-directory", id="change-directory"),
        pytest.param("change-directory-inline", id="change-directory-inline"),
    ],
)
def test_should_keep_devices_hidden_when_a_registered_command_unsets_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool, cleanup: str
) -> None:
    # Given: the real Triton CPU row's environment cleanup also unsets device masks.
    prefix = ["env", *[part for name in _DEVICE_VARIABLES for part in ("-u", name)]]
    expected_directory = tmp_path
    if cleanup == "clear":
        prefix.insert(1, "-i")
    elif cleanup == "terminator-assignment":
        prefix.extend(["--", "HIP_VISIBLE_DEVICES=0"])
    elif cleanup.startswith("change-directory"):
        # Each env prefix descends one level. Dropping either change must fail the probe.
        prefix[1:1] = ["--chdir=child"] if cleanup.endswith("inline") else ["-C", "child"]
        expected_directory = tmp_path / "child"
        if nested:
            expected_directory /= "child"
        expected_directory.mkdir(parents=True)
    probe = (
        "import os, sys; "
        f"sys.exit(0 if os.getcwd() == {str(expected_directory)!r} and "
        f"all(os.environ.get(key) == '' for key in {_DEVICE_VARIABLES!r}) else 3)"
    )
    command = tuple(prefix * (2 if nested else 1) + [sys.executable, "-c", probe])
    component = _component()
    component = replace(component, gates={"test": (command,)})
    registry = repository(tmp_path)
    logs = tmp_path / "prefix-logs"
    logs.mkdir()
    for name in _DEVICE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    env_host = str(fixture_executable("env"))
    resolved = tuple(env_host if part == "env" else part for part in command)
    component = replace(component, gates={"test": (resolved,)})
    # When: the real row launcher executes the command with the no-GPU policy.
    passed, commands = native_rows.run_rows(
        registry, [component], execution.NativeOptions(no_gpu=True), {}, logs
    )
    # Then: env cleanup cannot reopen devices, even through another env prefix.
    assert passed is True
    assert commands[0]["observed_exit"] == 0


def _plan(authority: _RecordingAuthority, scope: str) -> gpu_authority.GpuPlan:
    scopes = {(_COMPONENT, "test"): {_NEEDS_DEVICE: scope}}
    return gpu_authority.GpuPlan(cast("gpu_authority.GpuAuthority", authority), scopes)


@pytest.mark.parametrize(
    ("scope", "no_gpu", "authority_on", "hidden"),
    [
        (gpu_authority.FREE, False, True, True),
        (gpu_authority.DECLARED, False, True, False),
        (gpu_authority.WHOLE, False, True, False),
        (gpu_authority.FREE, False, False, False),
        (gpu_authority.WHOLE, True, False, True),
        (gpu_authority.FREE, True, False, True),
    ],
    ids=[
        "free-with-authority",
        "declared-with-authority",
        "whole-with-authority",
        "free-without-authority",
        "whole-no-gpu",
        "free-no-gpu",
    ],
)
def test_should_hide_the_devices_only_when_the_command_is_not_marked_as_gpu_work(
    scope: str, no_gpu: bool, authority_on: bool, hidden: bool
) -> None:
    # Given: a command scope, the mode and whether the authority is on.
    # When: the runner asks whether the command runs with the devices hidden.
    observed = gpu_authority.hides_devices(scope, no_gpu=no_gpu, authority_on=authority_on)
    # Then: only an unmarked command under the authority, or any command in no-GPU mode, is hidden.
    assert observed is hidden


def test_should_fail_a_command_that_touches_the_gpu_when_it_is_not_marked_as_gpu_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the authority on, and a command that needs a device but is marked free.
    authority = _RecordingAuthority(tmp_path / "gpu.lock")
    options = execution.NativeOptions(gpu=_plan(authority, gpu_authority.FREE))
    # When: the row runs.
    passed, commands = _run(tmp_path, monkeypatch, options)
    # Then: it fails by itself under its own name, and it never asked for the lock.
    assert passed is False
    assert [(row["component"], row["gate"], row["observed_exit"]) for row in commands] == [
        (_COMPONENT, "test", 3)
    ]
    assert authority.jobs == []


def test_should_take_the_lock_and_see_the_device_when_the_command_is_marked_as_gpu_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the authority on, and the same command marked as GPU work.
    authority = _RecordingAuthority(tmp_path / "gpu.lock")
    options = execution.NativeOptions(gpu=_plan(authority, gpu_authority.DECLARED))
    # When: the row runs.
    passed, _commands = _run(tmp_path, monkeypatch, options)
    # Then: it asked for the lock once, and ran with the devices visible, so it passed.
    assert passed is True
    assert [job.scope for job in authority.jobs] == [gpu_authority.DECLARED]


def test_should_not_run_a_gpu_command_when_the_no_gpu_mode_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the no-GPU mode, and a command its row declares as GPU work.
    scopes = {(_COMPONENT, "test"): {_NEEDS_DEVICE: gpu_authority.DECLARED}}
    options = execution.NativeOptions(no_gpu=True, scopes=scopes)
    # When: the row runs.
    passed, commands = _run(tmp_path, monkeypatch, options)
    # Then: it is left out without failing the run, and it is listed as skipped, not as run.
    assert passed is True
    assert [(row["component"], row["gate"], row["disposition"]) for row in commands] == [
        (_COMPONENT, "test", gpu_authority.SKIPPED_NO_GPU)
    ]
    assert commands[0]["observed_exit"] is None


def test_should_run_an_unmarked_command_hidden_when_the_no_gpu_mode_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the no-GPU mode, and a command that needs a device but is not declared GPU work.
    options = execution.NativeOptions(no_gpu=True, scopes={})
    # When: the row runs, with no lock and no authority.
    passed, commands = _run(tmp_path, monkeypatch, options)
    # Then: it ran with the GPU hidden, so the command that needs a device failed and is named.
    assert passed is False
    assert [row["observed_exit"] for row in commands] == [3]


def test_should_name_the_skipped_disposition_alike_when_both_packages_are_compared() -> None:
    # Given: the constant the front door reports and the one the scheduler accepts.
    # When: they are compared.
    # Then: they are the same string.
    assert gpu_authority.SKIPPED_NO_GPU == gate_execution.SKIPPED_NO_GPU


def _skipped(component: str, gate: str, index: int) -> dict[str, object]:
    return {
        "component": component,
        "gate": gate,
        "argv": [f"{gate}-{index}"],
        "observed_exit": None,
        "disposition": gpu_authority.SKIPPED_NO_GPU,
    }


def test_should_not_count_a_gate_as_run_when_its_only_command_was_skipped() -> None:
    # Given: a gate with one command and a gate with two, and one skipped command in each.
    selected = [
        QualityComponent(
            "only",
            "interpreted",
            Path("only"),
            {"test": (("a",),), "lint": (("b",), ("c",))},
            SourceBudgets(450, 80, 300, 10),
        )
    ]
    commands = [_skipped("only", "test", 0), _skipped("only", "lint", 1)]
    # When: the run is summarised.
    summary = native_rows.partial_summary(selected, commands)
    # Then: the run is partial, both skipped commands are listed, and only the gate whose single
    # command was skipped is reported as not run (the other gate ran one of its two commands).
    assert summary["partial"] is True
    assert [row["gate"] for row in summary["skipped_commands"]] == ["test", "lint"]
    assert summary["gates_not_run"] == ["only:test"]


def test_should_report_a_complete_run_when_nothing_was_skipped() -> None:
    # Given: a command that ran.
    selected = [_component()]
    commands = [{"component": _COMPONENT, "gate": "test", "argv": ["x"], "observed_exit": 0}]
    # When: the run is summarised.
    summary = native_rows.partial_summary(selected, commands)
    # Then: it is not partial and names nothing.
    assert summary == {"partial": False, "skipped_commands": [], "gates_not_run": []}


def test_should_mark_the_result_partial_when_a_native_check_skipped_a_gpu_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the no-GPU mode on a registered row that declares one GPU command, with stubs for
    # everything outside the row runner.
    registry = repository(tmp_path)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: None)
    monkeypatch.setattr(execution, "_quality_ready", lambda *_args: None)
    monkeypatch.setattr(execution, "_global_checks", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(changed_components, "changed_shared", lambda *_args: set())
    monkeypatch.setattr(
        coverage_rust_environment, "registered_gate_inputs", lambda *_args, **_kwargs: {}
    )
    bootstrap = importlib.import_module("kamerton_quality.bootstrap")
    monkeypatch.setattr(bootstrap, "require_engine_runtime", lambda *_args: None)
    monkeypatch.setattr(native_rows, "run_logged", lambda *_args, **_kwargs: 0)
    # When: the check runs.
    result = execution.native(
        registry,
        registry.select(None, "python_jax"),
        "check",
        None,
        execution.NativeOptions("fixture-base", no_gpu=True),
    )
    # Then: the envelope is partial and lists the skipped command, and the summary line says so.
    assert result["partial"] is True
    assert [(row["component"], row["gate"]) for row in result["skipped_commands"]] == [
        ("python_jax", "test")
    ]
    assert "PARTIAL RUN" in capsys.readouterr().err


def test_should_name_the_commit_and_the_worktree_state_when_a_run_starts(tmp_path: Path) -> None:
    # Given: a repository with one commit, then an uncommitted change.
    for command in (
        ["init", "--quiet"],
        [
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "commit",
            "--allow-empty",
            "--quiet",
            "-m",
            "first",
        ],
    ):
        subprocess.run([str(fixture_executable("git")), "-C", str(tmp_path), *command], check=True)
    head = subprocess.run(
        [str(fixture_executable("git")), "-C", str(tmp_path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    clean = execution.source_banner(tmp_path)
    (tmp_path / "changed.txt").write_text("x")
    # When: the banner is written for the clean and the changed worktree.
    dirty = execution.source_banner(tmp_path)
    # Then: both name the commit, and only the second says the worktree is not clean.
    assert clean == f"source: {head}, worktree clean"
    assert dirty == f"source: {head}, worktree NOT clean"


def _probe_child_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parent: str | None, prefix: list[str]
) -> dict[str, str | None]:
    for name in _DEVICE_VARIABLES:
        if parent is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, parent)
    probe = (
        "import json, os; "
        f"print(json.dumps({{name: os.environ.get(name) for name in {_DEVICE_VARIABLES!r}}}))"
    )
    output_path = tmp_path / "child-visibility.json"
    with output_path.open("wb") as output:
        status = execution.run_command(ROOT, [*prefix, sys.executable, "-c", probe], output=output)
    assert status == 0
    return cast(dict[str, str | None], json.loads(output_path.read_text()))


@pytest.mark.parametrize(
    "parent",
    [
        pytest.param("-1", id="parent-minus-one"),
        pytest.param("2", id="parent-device-2"),
        pytest.param("", id="parent-empty"),
        pytest.param(None, id="parent-unset"),
    ],
)
@pytest.mark.parametrize(
    "nested",
    [
        pytest.param("direct", id="explicit-empty-direct"),
        pytest.param("nested-unset", id="explicit-empty-then-nested-unset"),
        pytest.param("nested-ignore", id="explicit-empty-then-nested-ignore"),
        pytest.param("nested-nonempty", id="explicit-empty-then-nested-nonempty"),
        pytest.param("per-var-partial", id="explicit-empty-one-variable"),
    ],
)
def test_should_keep_explicit_empty_visibility_masks_when_nested_env_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parent: str | None, nested: str
) -> None:
    # Given: a real env command that explicitly hides device visibility, optionally nested.
    env_bin = str(fixture_executable("env"))
    hide_all = [f"{name}=" for name in _DEVICE_VARIABLES]
    if nested == "direct":
        prefix = [env_bin, *hide_all]
    elif nested == "nested-unset":
        prefix = [
            env_bin,
            *hide_all,
            env_bin,
            *[part for name in _DEVICE_VARIABLES for part in ("-u", name)],
        ]
    elif nested == "nested-ignore":
        prefix = [env_bin, *hide_all, env_bin, "-i"]
    elif nested == "nested-nonempty":
        prefix = [env_bin, *hide_all, env_bin, *[f"{name}=0" for name in _DEVICE_VARIABLES]]
    else:
        prefix = [env_bin, "HIP_VISIBLE_DEVICES=", env_bin, "-u", "HIP_VISIBLE_DEVICES"]
    # When: the real executor runs the command and inspects the child's environment.
    observed = _probe_child_visibility(tmp_path, monkeypatch, parent, prefix)
    # Then: explicit empty hides remain empty while untouched variables keep the parent boundary.
    if nested == "per-var-partial":
        expected = {
            "HIP_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": parent,
            "CUDA_VISIBLE_DEVICES": parent,
        }
    else:
        expected = dict.fromkeys(_DEVICE_VARIABLES, "")
    assert observed == expected


@pytest.mark.parametrize(
    "parent",
    [
        pytest.param("-1", id="parent-minus-one"),
        pytest.param("2", id="parent-device-2"),
        pytest.param("", id="parent-empty"),
    ],
)
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("unset", id="env-unset"),
        pytest.param("ignore", id="env-ignore"),
        pytest.param("nonempty", id="env-nonempty-reassignment"),
        pytest.param("empty-then-nonempty", id="env-empty-then-nonempty"),
    ],
)
def test_should_retain_parent_visibility_when_env_unsets_clears_or_reassigns_nonempty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parent: str, mode: str
) -> None:
    # Given: a restricted or hidden parent and an env prefix that does not end with an empty hide.
    env_bin = str(fixture_executable("env"))
    if mode == "unset":
        prefix = [env_bin, *[part for name in _DEVICE_VARIABLES for part in ("-u", name)]]
    elif mode == "ignore":
        prefix = [env_bin, "-i"]
    elif mode == "nonempty":
        prefix = [env_bin, *[f"{name}=0" for name in _DEVICE_VARIABLES]]
    else:
        prefix = [
            env_bin,
            *[f"{name}=" for name in _DEVICE_VARIABLES],
            *[f"{name}=0" for name in _DEVICE_VARIABLES],
        ]
    # When: the real executor runs the command and inspects the child's environment.
    observed = _probe_child_visibility(tmp_path, monkeypatch, parent, prefix)
    # Then: the parent boundary is preserved without widening.
    assert observed == dict.fromkeys(_DEVICE_VARIABLES, parent)


def test_should_preserve_empty_masks_on_registered_cpu_rows_when_parent_restricts_devices() -> None:
    # Given: the live quality-gate registry rows declaring explicit empty masks or GPU unsets.
    registry = Registry.load(ROOT)
    rows = registry.select(None, None)
    explicit_empty_rows: list[tuple[str, str, str, list[str]]] = []
    gpu_unset_rows: list[list[str]] = []
    for row in rows:
        component_id = str(row["component_id"])
        for source_name, gate_map in (
            ("gates", row["gates"]),
            (
                "standalone_cpu_gates",
                (row.get("development") or {}).get("standalone_cpu_gates") or {},
            ),
        ):
            for gate_name, commands in gate_map.items():
                for argv in commands:
                    if all(f"{name}=" in argv for name in _DEVICE_VARIABLES):
                        explicit_empty_rows.append(
                            (component_id, source_name, gate_name, list(argv))
                        )
                    elif any(name in argv for name in _DEVICE_VARIABLES):
                        gpu_unset_rows.append(list(argv))
    # When: preserve_device_visibility rewrites every row across inherited -1, 2, empty, and unset.
    empty_results = [
        process_environment.parse_env_prefix(
            process_environment.preserve_device_visibility(
                argv, {} if parent is None else dict.fromkeys(_DEVICE_VARIABLES, parent)
            )
        )
        for parent in ("-1", "2", "", None)
        for _cid, _src, _gate, argv in explicit_empty_rows
    ]
    gpu_results = [
        (
            parent,
            process_environment.parse_env_prefix(
                process_environment.preserve_device_visibility(
                    argv, {} if parent is None else dict.fromkeys(_DEVICE_VARIABLES, parent)
                )
            ),
        )
        for parent in ("-1", "2", "", None)
        for argv in gpu_unset_rows
    ]
    # Then: all explicit-empty rows stay empty and all GPU unset rows retain parent restrictions.
    julia_reactant_rows = [
        (source_name, argv[-1])
        for component_id, source_name, gate_name, argv in explicit_empty_rows
        if component_id == "julia"
        and gate_name == "test"
        and argv[-1] == "src/julia/Kamerton/test/reactant/runtests.jl"
    ]
    assert sorted(julia_reactant_rows) == [
        ("gates", "src/julia/Kamerton/test/reactant/runtests.jl"),
        ("standalone_cpu_gates", "src/julia/Kamerton/test/reactant/runtests.jl"),
    ]
    assert explicit_empty_rows and gpu_unset_rows
    assert all(
        parsed.assignments.get(name) == "" for parsed in empty_results for name in _DEVICE_VARIABLES
    )
    for parent, parsed in gpu_results:
        if parent is None:
            assert all(name in parsed.unset for name in _DEVICE_VARIABLES)
        else:
            assert all(parsed.assignments.get(name) == parent for name in _DEVICE_VARIABLES)
