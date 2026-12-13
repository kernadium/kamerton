"""Unmocked live-tree partial-mode admit and prepare tests outside _COVERAGE_MODULES."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import rfc8785
from kamerton_quality import bootstrap
from kamerton_quality.coverage_core import coverage_architecture
from kamerton_quality.coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_observations, coverage_raw_reuse
from kamerton_quality.coverage_evidence.coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope
from kamerton_quality.coverage_execution import (
    coverage_execution,
    coverage_execution_commands,
    coverage_execution_dependencies,
    coverage_execution_parallel,
    coverage_failure,
)
from kamerton_quality.development import development_runtime
from kamerton_quality.gate_registry import load_engine_ids
from kamerton_quality.language_verification import capture, refactoring, session

from tools.quality.tests.checkout.test_development_refactoring import _RUNTIME

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SHA256_HEX_LENGTH = 64
_SOURCE = {"KAMERTON_SOURCE_COMMIT": "a" * 40, "KAMERTON_SOURCE_TREE": "b" * 40}
_REUSE_CONTEXT = {
    "source_commit": "a" * 40,
    "source_tree": "b" * 40,
    "runtime_sha256": "c" * 64,
    "execution_environment_sha256": "d" * 64,
    "local_environment_sha256": "e" * 64,
}
_PREFLIGHT_IDS = {
    "coverage_census",
    "dotnet_build_release",
    "dotnet_restore_locked",
    "integrity_check_tests",
    "integrity_mutate_checkers",
}


class _NoopCallbacks:
    @staticmethod
    def prepare(*_args: object) -> None:
        return None


def _install_readonly_admission_seams(
    monkeypatch: pytest.MonkeyPatch,
    policy: refactoring.Policy,
    decision_override: Path | None,
) -> None:
    """Keep live policy/decision/layout checks real while avoiding live build/ writes."""
    orig_default_paths = coverage_execution.default_coverage_paths
    orig_static_fields = coverage_dotnet_build.static_input_fields

    def live_paths(root: Path) -> coverage_execution.CoveragePaths:
        paths = orig_default_paths(root)
        return replace(paths, decision_path=decision_override) if decision_override else paths

    def readonly_prepare_environment(
        root: Path,
        *,
        runner_environment: Mapping[str, str] | None = None,
        scope: CoverageScope = FULL_COVERAGE_SCOPE,
    ) -> tuple[coverage_execution._RunState, tuple[Mapping[str, object], ...]]:
        del runner_environment
        paths = live_paths(root)
        engines = load_engine_ids(paths.engine_registry_path, repository_root=root)
        commands = coverage_execution_dependencies.registered_commands(root)
        arch = coverage_architecture.resolve_architecture_binding(root, engines)
        carrier = coverage_execution._RunState(
            root,
            paths,
            {},
            "dotnet_educational" in engines,
            architecture_binding=arch,
            rust_selected_engines=scope.rust_engines,
        )
        return carrier, commands

    def static_fields_without_staging(
        repository_root: Path,
        census: coverage_dotnet.DotnetCoverageCensus,
        execution_policy: Mapping[str, object],
        *,
        require_staged: bool = True,
    ) -> Mapping[str, object]:
        del require_staged
        return orig_static_fields(
            repository_root,
            census,
            execution_policy,
            require_staged=False,
        )

    monkeypatch.setattr(refactoring, "load", lambda _root: policy)
    monkeypatch.setattr(coverage_raw_reuse, "source_environment", lambda *_args: _SOURCE)
    monkeypatch.setattr(development_runtime, "observe_runtime", lambda *_args: _RUNTIME)
    monkeypatch.setattr(coverage_execution, "default_coverage_paths", live_paths)
    monkeypatch.setattr(coverage_execution_commands, "default_coverage_paths", live_paths)
    monkeypatch.setattr(coverage_execution, "_prepare_environment", readonly_prepare_environment)
    monkeypatch.setattr(
        coverage_observations, "current_reuse_context", lambda _root, **_kwargs: _REUSE_CONTEXT
    )
    monkeypatch.setattr(
        bootstrap,
        "require_engine_runtime",
        lambda root, _engine: root / "requirements/quality.lock.txt",
    )
    monkeypatch.setattr(coverage_dotnet_build, "static_input_fields", static_fields_without_staging)


def _install_preflight_command_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], coverage_raw_reuse.CoveragePart]:
    """Record preflight command launches after real input binding without mutating live build/."""
    launched: list[str] = []
    integrity = coverage_raw_reuse.CoveragePart("integrity", {}, {}, (), {}, {}, "", (), {})

    def launch_stub(
        _state: coverage_execution._RunState, command: Mapping[str, object]
    ) -> tuple[tuple[str, ...], int]:
        launched.append(str(command["id"]))
        return tuple(str(arg) for arg in cast(list[object], command["argv"])), 0

    def finish_stub(
        state: coverage_execution._RunState,
        command: Mapping[str, object],
        _status: int,
        _final: bool,
    ) -> None:
        if command["id"] == "dotnet_build_release":
            state.bound = state.prebuild_sha256, {}

    monkeypatch.setattr(coverage_failure, "recover_round", lambda _root: None)
    monkeypatch.setattr(session, "_fresh_collection", lambda _current: None)
    monkeypatch.setattr(coverage_execution, "_initialize_dotnet_round", lambda *_args: None)
    monkeypatch.setattr(coverage_execution_parallel, "_part_callbacks", lambda _h: _NoopCallbacks())
    monkeypatch.setattr(coverage_execution, "_launch_command", launch_stub)
    monkeypatch.setattr(coverage_execution, "_finish_command", finish_stub)
    monkeypatch.setattr(coverage_execution, "validate_execution_prerequisites", lambda *_args: None)
    monkeypatch.setattr(session, "require_unchanged", lambda _current: _RUNTIME)
    monkeypatch.setattr(
        capture,
        "run_part",
        lambda _current, part_id, _directory: (
            (integrity, ()) if part_id == "integrity" else pytest.fail(f"unexpected {part_id}")
        ),
    )
    return launched, integrity


@pytest.mark.parametrize(
    ("mode", "overrides"),
    (
        pytest.param("partial-dotnet-enforced", {"dotnet": refactoring.ENFORCED}, id="partial"),
        pytest.param(
            "partial-rust-educational",
            {"rust_educational": refactoring.ENFORCED},
            id="partial-rust-educational",
        ),
        pytest.param(
            "all-enforced",
            dict.fromkeys(refactoring.UNITS, refactoring.ENFORCED),
            id="all-enforced",
        ),
    ),
)
def test_should_bind_live_repository_inputs_when_partial_or_full_mode_admits_and_prepares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, overrides: Mapping[str, str]
) -> None:
    # Given: The real repository tree and a partial or full Policy outside _COVERAGE_MODULES.
    relative = Path(__file__).resolve().relative_to(_REPOSITORY_ROOT).as_posix()
    assert not refactoring.suspended_tool_path(relative)
    policy = refactoring.Policy(
        dict.fromkeys(refactoring.UNITS, refactoring.SUSPENDED) | dict(overrides)
    )
    _install_readonly_admission_seams(monkeypatch, policy, decision_override=None)
    launched, integrity = _install_preflight_command_recorder(monkeypatch)
    attempt = tmp_path / "attempt"
    # When: Real session.admit and session.prepare execute unmocked live-tree input binding.
    admitted = session.admit(_REPOSITORY_ROOT, attempt)
    prepared = session.prepare(admitted)
    # Then: Live COV-001 census and preflight binding succeed across the real repository tree.
    assert admitted.collects("dotnet") is (mode != "partial-rust-educational")
    assert admitted.collects("rust") is (mode != "partial-dotnet-enforced")
    assert admitted.coverage_scope.rust_engines == (
        frozenset({"rust_educational"}) if mode == "partial-rust-educational" else None
    )
    assert prepared.coverage_failure is None
    assert len(prepared.state.prebuild_sha256) == _SHA256_HEX_LENGTH
    assert set(launched) == _PREFLIGHT_IDS
    assert prepared.integrity == integrity
    assert json.loads((attempt / "preflight.json").read_text())["failure"] is None


@pytest.mark.parametrize(
    "omitted_root",
    (
        pytest.param("tools/benchmark-tui", id="benchmark-tui"),
        pytest.param("src/mojo/tests/calibrated", id="mojo-calibrated"),
    ),
)
def test_should_fail_live_tree_partial_preflight_when_declared_non_source_root_is_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, omitted_root: str
) -> None:
    # Given: Live COV-001.json mutated to omit one declared non-source Python root.
    decision = json.loads((_REPOSITORY_ROOT / "spec/decisions/COV-001.json").read_bytes())
    original_roots = decision["denominator"]["non_source_roots"]
    assert omitted_root in original_roots
    decision["denominator"]["non_source_roots"] = [
        root for root in original_roots if root != omitted_root
    ]
    unclassified_decision = tmp_path / "COV-001.json"
    unclassified_decision.write_bytes(rfc8785.dumps(decision))
    policy = refactoring.Policy(
        dict.fromkeys(refactoring.UNITS, refactoring.SUSPENDED) | {"dotnet": refactoring.ENFORCED}
    )
    _install_readonly_admission_seams(monkeypatch, policy, decision_override=unclassified_decision)
    launched, _integrity = _install_preflight_command_recorder(monkeypatch)
    attempt = tmp_path / "attempt"
    # When: Real session.admit and session.prepare bind inputs against the real repository tree.
    admitted = session.admit(_REPOSITORY_ROOT, attempt)
    prepared = session.prepare(admitted)
    # Then: Shared preflight fails closed at coverage_input_binding naming the omitted root.
    assert prepared.coverage_failure is not None
    assert prepared.coverage_failure["step"] == "coverage_input_binding"
    assert prepared.coverage_failure["error_type"] == "CoverageError"
    error_text = str(prepared.coverage_failure["error"])
    assert "COV001_UNCLASSIFIED_SOURCE" in error_text
    assert f"{omitted_root}/" in error_text
    assert launched == []
    assert prepared.integrity is None
    preflight_doc = json.loads((attempt / "preflight.json").read_text())
    assert preflight_doc["failure"] == prepared.coverage_failure
