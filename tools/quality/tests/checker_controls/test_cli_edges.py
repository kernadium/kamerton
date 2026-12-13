"""Branch-focused tests for source-tree quality command routing."""

from __future__ import annotations

import argparse
import json
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from kamerton_build import dotnet_stamp
from kamerton_quality import cli
from kamerton_quality.coverage_core.coverage_gate import (
    CoverageError,
    canonical_json_bytes,
    sha256_file,
)
from kamerton_quality.coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import coverage_execution, coverage_failure
from kamerton_quality.coverage_rust import coverage_rust_input
from kamerton_quality.gate_registry import RegistryError

from tools.quality.tests.checker_controls.cli_execution_support import (
    _command,
    _dotnet_execution_decision,
    _install_dotnet_environment,
    _install_reuse_context,
    _install_scripted_core,
    script_launches,
    stub_minimal_coverage_execution,
)
from tools.quality.tests.coverage_core.coverage_core_test_support import install_decision

_ENTRY_EXIT_CODE = 7
_INPUT_SHA256 = "a" * 64


def _verify_arguments(root: Path) -> argparse.Namespace:
    return cli.build_parser().parse_args(
        [
            "coverage",
            "verify",
            "--repository-root",
            str(root),
            "--census",
            "census.json",
            "--checker-receipt",
            "check.json",
            "--mutation-receipt",
            "mutation.json",
            "--input",
            "python=build/coverage/python/coverage.json",
            "--output-root",
            "build/coverage/results",
        ]
    )


def _write_pending(root: Path, command: dict[str, object]) -> Path:
    directory = root / "build/coverage/evidence-pending" / _INPUT_SHA256
    directory.mkdir(parents=True)
    report = {
        "execution": {
            "self_verifying_command": {
                "argv": command["argv"],
                "expected_exit": command["expected_exit"],
                "id": command["id"],
                "observation_boundary": "outer coverage execute runner",
            }
        }
    }
    raw_path = directory / "python-coverage.json"
    report_path = directory / "coverage-report.json"
    raw_path.write_text("{}", encoding="utf-8")
    report_path.write_bytes(canonical_json_bytes(report))
    (directory / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(path)}  {path.name}\n" for path in sorted((report_path, raw_path))),
        encoding="ascii",
    )
    return directory


def test_should_reject_aggregate_when_component_census_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an aggregate run whose component census has drifted
    monkeypatch.setattr(
        cli,
        "validate_quality_registry",
        lambda *_args: (SimpleNamespace(component_id="quality_tools"),),
    )
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path: ())

    # When: the aggregate command validates its components
    with pytest.raises(RegistryError, match="component or engine census"):
        # Then: the mismatched census is rejected
        cli._run_check(
            argparse.Namespace(
                repository_root=tmp_path, require_complete=True, comparison_ref="fixture-base"
            )
        )


def test_should_return_failure_when_one_registered_gate_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an aggregate run with one registered failing gate
    monkeypatch.setattr(cli, "validate_quality_registry", lambda *_args: ())
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path: ())
    monkeypatch.setattr(cli, "run_registered_gates", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(cli, "run_source_tree_checks", lambda *_args: True)
    monkeypatch.setattr(cli.architecture_edges, "run_gate", lambda _root: True)
    monkeypatch.setattr(cli, "verify_dependency_inventory", lambda _root: None)
    monkeypatch.setattr(cli, "check_dependency_document", lambda _root: None)

    # When: the aggregate command executes every gate
    exit_code = cli._run_check(
        argparse.Namespace(
            repository_root=tmp_path, require_complete=False, comparison_ref="fixture-base"
        )
    )

    # Then: the command returns a failure result
    assert exit_code == 1


def test_should_reject_invalid_coverage_verify_inputs_when_validation_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: stale, missing, and malformed coverage-verification inputs
    arguments = _verify_arguments(tmp_path)
    monkeypatch.setattr(cli, "coverage_input", lambda *_args: (_INPUT_SHA256, {}, (), ()))
    monkeypatch.setattr(cli, "load_engine_ids", lambda _path, **_kwargs: ())
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())
    observed: list[str] = []

    # When: coverage input validation runs
    monkeypatch.setattr(cli, "load_json_object", lambda _path: {"coverage_input_sha256": "stale"})
    with pytest.raises(CoverageError) as caught:
        cli._run_verify(arguments)
    observed.append(caught.value.rule_id)
    monkeypatch.setattr(
        cli, "load_json_object", lambda _path: {"coverage_input_sha256": _INPUT_SHA256}
    )
    arguments.input = []
    with pytest.raises(CoverageError) as caught:
        cli._run_verify(arguments)
    observed.append(caught.value.rule_id)
    arguments.input = ["python=wrong.json"]
    with pytest.raises(CoverageError) as caught:
        cli._run_verify(arguments)
    observed.append(caught.value.rule_id)

    # Then: the invalid arguments are rejected
    assert observed == [
        "COV001_STALE_INTEGRITY_RECEIPT",
        "COV001_INVALID_INPUT",
        "COV001_INVALID_INPUT",
    ]


def test_should_validate_both_integrity_receipts_when_census_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: matching census data whose .NET tuple is reloaded as a JSON array
    digests = {
        "dotnet_source_census": (
            {"byte_count": 1, "path": "src/dotnet/Fixture.cs", "sha256": "b" * 64},
        )
    }
    serialized_digests = json.loads(canonical_json_bytes(digests))
    calls: list[str] = []
    monkeypatch.setattr(
        coverage_execution,
        "load_json_object",
        lambda _path: {
            "coverage_input_sha256": _INPUT_SHA256,
            "input_digests": serialized_digests,
        },
    )

    def record(path: Path, *_args: object, **_kwargs: object) -> dict[str, object]:
        calls.append(path.name)
        return {}

    monkeypatch.setattr(coverage_execution, "load_integrity_receipt", record)

    # When: integrity verification runs
    cli._validate_execution_prerequisites(tmp_path, _INPUT_SHA256, digests)

    # Then: both receipts are validated successfully
    assert calls == ["check-tests.json", "mutate-checkers.json"]


def test_should_reject_stale_census_when_integrity_receipts_are_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: pending integrity receipts paired with a stale census
    monkeypatch.setattr(coverage_execution, "load_json_object", lambda _path: {})

    # When: receipt validation compares the census
    with pytest.raises(CoverageError, match="COV001_STALE_INTEGRITY_RECEIPT"):
        # Then: the stale census is rejected
        cli._validate_execution_prerequisites(tmp_path, _INPUT_SHA256, {})


def test_should_bind_raw_output_when_receipt_fields_are_optional(tmp_path: Path) -> None:
    # Given: a coverage request whose receipt fields are omitted
    raw_path = tmp_path / "build/coverage/python/coverage.json"
    observations = ({"id": "fixture", "observed_exit": 0},)

    # When: the raw coverage output is bound
    without_raw = cli._execution_receipt(_INPUT_SHA256, observations)
    with pytest.raises(CoverageError, match="COV001_TAMPERED_RAW"):
        cli._raw_coverage_binding(tmp_path)
    raw_path.parent.mkdir(parents=True)
    raw_path.write_text("{}", encoding="utf-8")
    binding = cli._raw_coverage_binding(tmp_path)
    with_raw = cli._execution_receipt(_INPUT_SHA256, observations, binding)

    # Then: the optional receipts do not prevent binding
    assert "raw_coverage" not in without_raw
    assert with_raw["raw_coverage"] == binding


@pytest.mark.parametrize(
    "boundary",
    ["stable", "before_verify", "after_collection"],
    ids=["stable", "before_verify", "after_collection"],
)
def test_should_execute_all_commands_without_global_provenance_when_aggregate_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    # Given: every aggregate command route without a global provenance fixture
    install_decision(tmp_path)
    context = _install_reuse_context(monkeypatch, boundary)
    _install_scripted_core(monkeypatch)
    command_ids = (
        "integrity_check_tests",
        "integrity_mutate_checkers",
        "coverage_census",
        "python_coverage_erase",
        "python_coverage_run",
        "python_coverage_json",
        "coverage_verify",
    )
    commands = [_command(command_id) for command_id in command_ids]
    decision = {
        "execution": {
            "commands": commands,
            "environment": {"overrides": {"FIXTURE": "yes"}, "remove": ["PIP_INDEX_URL"]},
        }
    }
    calls: list[str] = []
    stub_minimal_coverage_execution(
        monkeypatch, _INPUT_SHA256, decision, lambda *_args: calls.append("prerequisites")
    )

    def complete(argv: tuple[str, ...], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        command_id = argv[-1]
        calls.append(command_id)
        if command_id == "python_coverage_json":
            raw_path = tmp_path / "build/coverage/python/coverage.json"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0)

    def finalize(*_args: object) -> Path:
        calls.append("finalized")
        return tmp_path

    script_launches(monkeypatch, complete)
    monkeypatch.setattr(coverage_execution, "finalize_outer_observation", finalize)

    # When: the aggregate command suite executes
    if boundary == "stable":
        exit_code = cli._run_execute(argparse.Namespace(repository_root=tmp_path))
    else:
        with pytest.raises(CoverageError, match="COV001_STALE_INTEGRITY_RECEIPT"):
            cli._run_execute(argparse.Namespace(repository_root=tmp_path))
        exit_code = None

    # Then: all routes complete using their local evidence
    expected_calls = [
        *command_ids[:3],
        "prerequisites",
        *command_ids[3:],
        "finalized",
    ]
    assert calls == (expected_calls[:-2] if boundary == "before_verify" else expected_calls)
    receipt = tmp_path / "build/coverage/runner-observations.json"
    if boundary == "stable":
        assert exit_code == 0
        assert json.loads(receipt.read_bytes())["test_reuse_context"] == context
    elif boundary == "before_verify":
        failed = json.loads(receipt.read_bytes())
        assert exit_code is None and failed["status"] == "failed"
        assert failed["commands"][-1]["observed_exit"] is None
        assert "COV001_STALE_INTEGRITY_RECEIPT" in failed["commands"][-1]["error"]
    else:
        assert exit_code is None and not receipt.exists()


@pytest.mark.usefixtures("staged_fixture_git")
def test_should_bind_both_raw_reports_when_dotnet_collection_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a .NET coverage collection producing two raw reports
    install_decision(tmp_path)
    _install_scripted_core(monkeypatch)
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            key: "a" * (40 if key.startswith("source_") else 64)
            for key in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )
    decision = _dotnet_execution_decision()
    monkeypatch.setattr(
        coverage_execution, "coverage_input", lambda *_args, **_kwargs: (_INPUT_SHA256, {}, (), ())
    )
    monkeypatch.setattr(coverage_execution, "load_coverage_decision", lambda _paths: decision)
    monkeypatch.setattr(
        coverage_execution,
        "load_engine_ids",
        lambda _path: ("dotnet_educational", "dotnet_optimized"),
    )
    monkeypatch.setattr(coverage_rust_input, "load_component_ids", lambda *_args: ())
    monkeypatch.setattr(coverage_execution, "validate_execution_prerequisites", lambda *_args: None)
    monkeypatch.setattr(coverage_execution, "finalize_outer_observation", lambda *_args: tmp_path)
    monkeypatch.setattr(coverage_dotnet_build, "stage_coverlet", lambda *_args: None)
    monkeypatch.setattr(coverage_execution, "_stage_test_git_executable", lambda *_args: None)
    monkeypatch.setattr(dotnet_stamp, "before_coverage_build", lambda *_args: ({}, ()))
    _install_dotnet_environment(tmp_path, monkeypatch)
    monkeypatch.setattr(coverage_dotnet_build, "restore_snapshot", lambda *_args: ())
    monkeypatch.setattr(coverage_dotnet_build, "capture_command", lambda *_args: 0)
    monkeypatch.setattr(
        coverage_dotnet,
        "verify_coverlet_toolchain",
        lambda *_args: "10.0.1",
    )
    monkeypatch.setattr(
        coverage_execution,
        "_complete_build",
        lambda state: setattr(state, "bound", (_INPUT_SHA256, {})),
    )
    monkeypatch.setattr(coverage_execution, "_post_collection", lambda _state: None)
    monkeypatch.setattr(coverage_failure, "clear_successful_round", lambda _root: None)

    def complete(argv: tuple[str, ...], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        if "python_coverage_json" in argv:
            path = tmp_path / "build/coverage/python/coverage.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"python":true}', encoding="utf-8")
        if "src/dotnet/Kamerton.TensorPack.Tests/Kamerton.TensorPack.Tests.csproj" in argv:
            path = tmp_path / "build/coverage/dotnet/coverlet.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"dotnet":true}', encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0)

    script_launches(monkeypatch, complete)
    # When: the collection command completes
    exit_code = cli._run_execute(argparse.Namespace(repository_root=tmp_path))
    receipt = json.loads((tmp_path / "build/coverage/execution-observations.json").read_bytes())
    # Then: both raw reports are bound into evidence
    assert exit_code == 0
    assert [item["id"] for item in receipt["commands"]][-6:] == [
        "python_coverage_json",
        "dotnet_coverlet_data_types_json",
        "dotnet_coverlet_educational_json",
        "dotnet_coverlet_optimized_json",
        "dotnet_coverlet_random_number_generation_json",
        "dotnet_coverlet_tensorpack_json",
    ]
    assert set(receipt["raw_coverage"]) == {"dotnet", "python"}


def test_should_reject_invalid_accounting_flags_when_main_reports_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the remaining dependency accounting handler with its required flag disabled
    invalid = (
        (cli._run_dependency_inventory, argparse.Namespace(repository_root=tmp_path, check=False)),
    )
    observed: list[str] = []

    # When: the CLI entry point processes the flags
    for handler, arguments in invalid:
        with pytest.raises(RegistryError) as caught:
            handler(arguments)
        observed.append(str(caught.value))
    monkeypatch.setattr(
        cli,
        "build_parser",
        lambda: SimpleNamespace(
            parse_args=lambda _argv: SimpleNamespace(
                handler=lambda _args: (_ for _ in ()).throw(ValueError("fixture"))
            )
        ),
    )
    exit_code = cli.main([])

    # Then: its real flag guard fires and main reports the independent handler error.
    assert observed == ["inventory-dependencies requires --check"]
    assert exit_code == 1
    assert "quality gate failed: fixture" in capsys.readouterr().err


def test_should_execute_module_entry_point_when_invoked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the quality module invoked through its module entry point
    monkeypatch.setattr(cli, "main", lambda: _ENTRY_EXIT_CODE)

    # When: Python executes the module
    with pytest.raises(SystemExit) as caught:
        runpy.run_module("kamerton_quality.__main__", run_name="__main__")

    # Then: the module propagates the CLI handler's exit code
    assert caught.value.code == _ENTRY_EXIT_CODE
