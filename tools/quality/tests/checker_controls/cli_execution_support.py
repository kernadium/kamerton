"""Synthetic execution and environment fixtures for quality command routing."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest
from kamerton_quality.coverage_core import coverage_architecture
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import (
    coverage_environment,
    coverage_execution,
    coverage_python_core,
    coverage_python_core_policy,
)
from kamerton_quality.coverage_rust import coverage_rust_input

_CONTEXT_BEFORE_VERIFY_CAPTURE = 2
_CONTEXT_AFTER_COLLECTION_CAPTURE = 3


def _command(command_id: str) -> dict[str, object]:
    if command_id == "python_coverage_run":
        return {
            "argv": ["fixture", "-m", "coverage", "run", "-m", "pytest", command_id],
            "expected_exit": 0,
            "id": command_id,
        }
    return {"argv": ["fixture", command_id], "expected_exit": 0, "id": command_id}


def script_launches(monkeypatch: pytest.MonkeyPatch, launch: Callable[..., object]) -> None:
    """Script every coverage child: forwarded launches and the .NET capture's subprocess.run."""
    monkeypatch.setattr(
        "kamerton_quality.coverage_execution.coverage_execution.subprocess.run", launch
    )
    monkeypatch.setattr(
        "kamerton_quality.execution_resources.run_forwarded",
        lambda argv, **options: getattr(launch(tuple(argv), **options), "returncode", 0),
    )


def _install_scripted_core(monkeypatch: pytest.MonkeyPatch) -> None:
    """Script the collector process in routing tests, not real measurement evidence."""

    def run_child(
        argv: Sequence[str], root: Path, environment: Mapping[str, str], log_stem: object = None
    ) -> subprocess.CompletedProcess[bytes]:
        assert log_stem is not None  # side-by-side collection gives each command its own log
        # The caller scripts subprocess.run; keep the real wrapper/observation validation intact.
        result = subprocess.run(tuple(argv), cwd=root, env=environment, check=False, shell=False)
        wrapper_index = argv.index(coverage_python_core.__name__)
        assert argv[wrapper_index - 1] == "-m"
        record = dict(coverage_python_core_policy.select_core(root, argv[wrapper_index + 1]))
        record.update(actual_core="SysMonitor", status="passed")
        marker = (coverage_python_core.MARKER + json.dumps(record) + "\n").encode()
        return subprocess.CompletedProcess(argv, result.returncode, stderr=marker)

    monkeypatch.setattr(coverage_python_core, "run_child", run_child)


def _dotnet_execution_decision() -> dict[str, object]:
    command_ids = (
        "integrity_check_tests",
        "integrity_mutate_checkers",
        "coverage_census",
        "python_coverage_erase",
        "python_coverage_run",
        "python_coverage_json",
    )
    commands = [_command(command_id) for command_id in command_ids]
    commands.append(
        {
            "argv": ["fixture", "coverage_verify", "--output-root", "evidence"],
            "expected_exit": 0,
            "id": "coverage_verify",
        }
    )
    live = json.loads(
        (Path(__file__).resolve().parents[4] / "spec/decisions/COV-001.json").read_bytes()
    )
    return {
        "execution": {
            "commands": commands,
            "dotnet_coverlet_merge_commands": live["execution"]["dotnet_coverlet_merge_commands"],
            "dotnet_preparation_commands": [
                {
                    "activation_engine_id": "dotnet_educational",
                    "environment_id": "dotnet_global_packages_discovery",
                    "phase": "activation_before_staging",
                    **_command("dotnet_global_packages_query"),
                },
                {
                    "activation_engine_id": "dotnet_educational",
                    "phase": "before_integrity",
                    **_command("dotnet_restore_locked"),
                },
                {
                    "activation_engine_id": "dotnet_educational",
                    "phase": "before_integrity",
                    **_command("dotnet_build_release"),
                },
            ],
            "environment": {"overrides": {}, "remove": []},
        }
    }


def _install_reuse_context(monkeypatch: pytest.MonkeyPatch, boundary: str) -> dict[str, str]:
    context = {
        key: "a" * (40 if key.startswith("source_") else 64)
        for key in coverage_observations._REUSE_CONTEXT_FIELDS
    }
    contexts = 0

    def capture_context(_root: Path, **_kwargs: object) -> dict[str, str]:
        nonlocal contexts
        contexts += 1
        changed = (boundary == "before_verify" and contexts == _CONTEXT_BEFORE_VERIFY_CAPTURE) or (
            boundary == "after_collection" and contexts == _CONTEXT_AFTER_COLLECTION_CAPTURE
        )
        return {**context, "runtime_sha256": "b" * 64} if changed else dict(context)

    monkeypatch.setattr(coverage_observations, "current_reuse_context", capture_context)
    return context


def _install_dotnet_environment(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = coverage_environment.DotnetHost(Path("/trusted/dotnet"), 1, "b" * 64)
    packages = root / "global-packages"
    packages.mkdir()
    monkeypatch.setattr(coverage_environment, "resolve_dotnet_host", lambda *_args: host)
    monkeypatch.setattr(coverage_environment, "reject_caller_overrides", lambda *_args: None)
    monkeypatch.setattr(
        coverage_environment,
        "activate_dotnet_environment",
        lambda *_args: coverage_environment.DotnetEnvironment({}, {}, packages, host),
    )
    binding = coverage_architecture.ArchitectureBinding("a" * 64, (), "b" * 64)
    monkeypatch.setattr(
        coverage_architecture, "resolve_architecture_binding", lambda *_args: binding
    )
    monkeypatch.setattr(
        coverage_environment,
        "runtime_attestation",
        lambda *_args: dict(coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE),
    )


def stub_minimal_coverage_execution(
    monkeypatch: pytest.MonkeyPatch,
    input_sha256: str,
    decision: Mapping[str, object],
    validate_prerequisites: Callable[..., object],
) -> None:
    """Stub zero-engine coverage execution inputs and prerequisites for CLI routing controls."""
    monkeypatch.setattr(
        coverage_execution, "coverage_input", lambda *_args: (input_sha256, {}, (), ())
    )
    monkeypatch.setattr(coverage_execution, "load_coverage_decision", lambda _paths: decision)
    monkeypatch.setattr(coverage_execution, "load_engine_ids", lambda _path: ())
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())
    monkeypatch.setattr(
        coverage_execution, "validate_execution_prerequisites", validate_prerequisites
    )
