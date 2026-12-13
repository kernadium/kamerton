"""Independent coverage collection, honest dependency refusal and failed-round custody."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality import cli
from kamerton_quality.coverage_core import coverage_gate
from kamerton_quality.coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import (
    coverage_execution,
    coverage_execution_commands,
    coverage_failure,
)
from kamerton_quality.coverage_rust import coverage_rust_lifecycle
from kamerton_quality.gate_registry import load_engine_ids, load_json_object
from kamerton_quality.source_ownership.source_ownership_roots import hardware_limits_selected

from tools.quality.tests.coverage_core.coverage_core_test_support import install_decision

_ROOT = Path(__file__).resolve().parents[4]
_INPUT_SHA256 = "a" * 64


def _commands() -> tuple[Mapping[str, object], ...]:
    execution = cast(
        Mapping[str, object], load_json_object(_ROOT / "spec/decisions/COV-001.json")["execution"]
    )
    return coverage_execution_commands._active_commands(
        execution,
        load_engine_ids(_ROOT / "spec/engines.json"),
        True,
        True,
        diagnostics_active=hardware_limits_selected(_ROOT),
    )


def _install_run(
    root: Path, monkeypatch: pytest.MonkeyPatch, commands: tuple[Mapping[str, object], ...]
) -> coverage_execution._RunState:
    install_decision(root)
    state = coverage_execution._RunState(
        root,
        coverage_execution.default_coverage_paths(root),
        {},
        True,
        bound=(_INPUT_SHA256, {}),
        prebuild_sha256=_INPUT_SHA256,
    )
    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: None)
    monkeypatch.setattr(coverage_execution, "_prepare_run", lambda _root: (state, commands))
    monkeypatch.setattr(coverage_execution, "_initialize_dotnet_round", lambda *_args: None)
    monkeypatch.setattr(coverage_execution, "_before_command", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(coverage_execution, "_complete_build", lambda _state: None)
    monkeypatch.setattr(coverage_execution, "_post_collection", lambda _state: None)
    monkeypatch.setattr(coverage_dotnet_build, "restore_snapshot", lambda *_args: ())
    monkeypatch.setattr(coverage_dotnet, "verify_coverlet_toolchain", lambda *_args: "fixture")
    monkeypatch.setattr(coverage_failure, "record_exit", lambda *_args: None)
    monkeypatch.setattr(
        coverage_execution, "_updated_binding", lambda _root, _identifier, prior: prior
    )
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            name: "a" * (40 if name.startswith("source_") else 64)
            for name in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )
    return state


@pytest.mark.parametrize(
    ("failed_id", "unavailable"),
    (
        pytest.param(
            "python_coverage_run",
            (
                "python_canonical_suite_coverage_combine",
                "python_canonical_suite_coverage_json",
                "python_coverage_combine",
                "python_coverage_json",
                "coverage_verify",
            ),
            id="canonical-fails-independent-suites-continue",
        ),
        pytest.param(
            "cpp_coverage_configure",
            (
                "cpp_coverage_build",
                "cpp_coverage_test",
                "hardware_limits_cpu_coverage_configure",
                "hardware_limits_cpu_coverage_build",
                "hardware_limits_cpu_coverage_test",
                "hardware_limits_rocm_coverage_configure",
                "hardware_limits_rocm_coverage_build",
                "hardware_limits_rocm_coverage_test",
                "cpp_coverage_merge",
                "cpp_llvm_cov_json",
                "coverage_verify",
            ),
            id="hip-fails-kokkos-and-julia-continue",
        ),
        pytest.param(
            "julia_reactant_bridge_coverage_build",
            (
                "julia_reactant_line_coverage",
                "julia_native_lcov",
                "julia_reactant_bridge_profile_list",
                "julia_reactant_bridge_coverage_merge",
                "julia_reactant_bridge_llvm_cov_json",
                "coverage_verify",
            ),
            id="bridge-fails-shared-host-and-other-families-continue",
        ),
        pytest.param(
            "dotnet_coverlet_educational_json",
            (
                "dotnet_coverlet_optimized_json",
                "dotnet_coverlet_random_number_generation_json",
                "dotnet_coverlet_tensorpack_json",
                "coverage_verify",
            ),
            id="mergewith-chain-refuses-other-families-continue",
        ),
    ),
)
def test_should_collect_other_components_when_one_producer_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_id: str, unavailable: tuple[str, ...]
) -> None:
    # Given: Actual authenticated command rows and one planted failing producer.
    commands = _commands()
    state = _install_run(tmp_path, monkeypatch, commands)
    launched: list[str] = []
    quarantined: list[BaseException] = []
    monkeypatch.setattr(
        coverage_rust_lifecycle,
        "quarantine_after_failure",
        lambda _state, error: quarantined.append(error),
    )

    def launch(_state: object, command: Mapping[str, object]) -> tuple[tuple[str, ...], int]:
        identifier = cast(str, command["id"])
        launched.append(identifier)
        return tuple(cast(list[str], command["argv"])), int(identifier == failed_id)

    monkeypatch.setattr(coverage_execution, "_launch_command", launch)
    # When: The ordinary executor encounters a failure, then completes independent work.
    with pytest.raises(coverage_gate.CoverageError, match=f"COV001_COMMAND_FAILED: {failed_id}"):
        coverage_execution.run_execute(tmp_path)
    receipt = json.loads((tmp_path / "build/coverage/runner-observations.json").read_bytes())
    rows = {row["id"]: row for row in receipt["commands"]}
    # Then: Other runnable rows execute; dependants have no invented exit and the round fails.
    assert sorted(launched) == sorted(
        str(command["id"]) for command in commands if command["id"] not in unavailable
    )
    assert [row["id"] for row in receipt["commands"]] == [command["id"] for command in commands]
    assert receipt["status"] == "failed"
    assert (
        tuple(row["id"] for row in receipt["commands"] if row.get("status") == "unavailable")
        == unavailable
    )
    assert all("observed_exit" not in rows[identifier] for identifier in unavailable)
    assert all(rows[identifier]["blocked_by"] for identifier in unavailable)
    assert rows[failed_id]["observed_exit"] == 1
    assert len(quarantined) == 1 and str(quarantined[0]) == rows[failed_id]["error"]
    assert len(state.observations) == len(commands)


def test_should_retain_every_failure_when_launch_and_later_independent_command_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A failed canonical launch, plus an independent Rust process with a nonzero exit.
    commands = _commands()
    _install_run(tmp_path, monkeypatch, commands)
    original = FileNotFoundError("planted launch failure")

    def launch(_state: object, command: Mapping[str, object]) -> tuple[tuple[str, ...], int]:
        if command["id"] == "python_coverage_run":
            raise original
        return tuple(cast(list[str], command["argv"])), int(command["id"] == "rust_llvm_cov_json")

    monkeypatch.setattr(coverage_execution, "_launch_command", launch)
    # When: Both failures occur through the ordinary executor's collection path.
    with pytest.raises(FileNotFoundError, match="planted launch failure") as refusal:
        coverage_execution.run_execute(tmp_path)
    receipt = json.loads((tmp_path / "build/coverage/runner-observations.json").read_bytes())
    failures = [row for row in receipt["commands"] if row.get("status") == "failed"]
    # Then: Original exception identity survives; unknown launch and actual exits stay distinct.
    assert refusal.value is original
    assert [row["id"] for row in failures] == ["python_coverage_run", "rust_llvm_cov_json"]
    assert [row["observed_exit"] for row in failures] == [None, 1]
    assert [row["error_type"] for row in failures] == ["FileNotFoundError", "CoverageError"]
    assert "planted launch failure" in failures[0]["error"]
    assert "COV001_COMMAND_FAILED: rust_llvm_cov_json" in failures[1]["error"]


@pytest.mark.parametrize(
    "failed_id",
    (
        pytest.param("dotnet_restore_locked", id="restore-prerequisite"),
        pytest.param("integrity_check_tests", id="integrity-prerequisite"),
    ),
)
def test_should_refuse_collection_when_authenticated_prerequisite_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_id: str
) -> None:
    # Given: One actual bound-input or integrity prerequisite fails before collection.
    commands = _commands()
    state = _install_run(tmp_path, monkeypatch, commands)
    if failed_id == "dotnet_restore_locked":
        state.bound = None

    def launch(_state: object, command: Mapping[str, object]) -> tuple[tuple[str, ...], int]:
        return tuple(cast(list[str], command["argv"])), int(command["id"] == failed_id)

    monkeypatch.setattr(coverage_execution, "_launch_command", launch)
    # When: The executor considers every row without consuming missing authenticated inputs.
    with pytest.raises(coverage_gate.CoverageError, match=f"COV001_COMMAND_FAILED: {failed_id}"):
        coverage_execution.run_execute(tmp_path)
    receipt = json.loads((tmp_path / "build/coverage/runner-observations.json").read_bytes())
    rows = {row["id"]: row for row in receipt["commands"]}
    # Then: Independent preflight runs; collection and final publication are unavailable.
    assert receipt["status"] == "failed"
    assert rows["integrity_mutate_checkers"].get("status") == (
        "unavailable" if failed_id == "dotnet_restore_locked" else None
    )
    assert rows["python_coverage_erase"]["status"] == "unavailable"
    assert rows["rust_llvm_cov_json"]["status"] == "unavailable"
    assert rows["cpp_coverage_configure"]["status"] == "unavailable"
    assert rows["julia_coverage_clean"]["status"] == "unavailable"
    assert rows["coverage_verify"]["status"] == "unavailable"
    assert receipt["coverage_input_sha256"] == (None if state.bound is None else _INPUT_SHA256)


def test_should_return_nonzero_when_independent_command_errors_are_collected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: Two independent commands fail through the ordinary coverage CLI handler.
    _install_run(tmp_path, monkeypatch, _commands())

    def launch(_state: object, command: Mapping[str, object]) -> tuple[tuple[str, ...], int]:
        return tuple(cast(list[str], command["argv"])), int(
            command["id"] in {"python_coverage_run", "rust_llvm_cov_json"}
        )

    monkeypatch.setattr(coverage_execution, "_launch_command", launch)
    # When: The real CLI executes the existing registered coverage command sequence.
    observed_exit = cli.main(["coverage", "execute", "--repository-root", str(tmp_path)])
    captured = capsys.readouterr()
    # Then: Both errors are captured, final verify is unavailable, and overall status is nonzero.
    assert observed_exit == 1
    assert "python_coverage_run exited 1" in captured.err
    assert "rust_llvm_cov_json exited 1" in captured.err
    assert "coverage command unavailable: coverage_verify" in captured.err
    assert "quality gate failed: COV001_COMMAND_FAILED" in captured.err


def test_should_preserve_successful_receipt_when_all_parallel_children_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Actual command rows with stubbed successful children and existing lifecycle guards.
    commands = _commands()
    state = _install_run(tmp_path, monkeypatch, commands)
    state.dotnet_active = False
    published: list[str] = []
    monkeypatch.setattr(
        coverage_execution,
        "finalize_outer_observation",
        lambda _root, _identity, command, _exit: published.append(str(command["id"])),
    )
    monkeypatch.setattr(
        coverage_execution,
        "_launch_command",
        lambda _state, command: (tuple(cast(list[str], command["argv"])), 0),
    )
    # When: The production executor completes the registered successful sequence.
    assert coverage_execution.run_execute(tmp_path) == 0
    receipt = json.loads((tmp_path / "build/coverage/runner-observations.json").read_bytes())
    # Then: Publication occurs once and the successful schema/order stays unchanged.
    assert published == ["coverage_verify"]
    assert receipt == {
        "commands": [
            {"id": command["id"], "argv": command["argv"], "observed_exit": 0}
            for command in commands
        ],
        "coverage_input_sha256": _INPUT_SHA256,
        "status": "passed",
        "test_reuse_context": state.test_reuse_context,
    }
