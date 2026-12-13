"""Behavior tests for protected coverage orchestration boundaries."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality import cli
from kamerton_quality.architecture_edges import architecture_edges_mutations
from kamerton_quality.checker_controls import checker_controls, checker_registry
from kamerton_quality.coverage_core import coverage_artifacts
from kamerton_quality.coverage_core.coverage_gate import CoverageError, canonical_json_bytes
from kamerton_quality.coverage_dotnet import coverage_dotnet_build
from kamerton_quality.coverage_evidence import coverage_observations
from kamerton_quality.coverage_execution import coverage_execution
from kamerton_quality.csharp.audit import RegisteredCSharpAudit
from kamerton_quality.decision_contracts import decision_contract_checks
from kamerton_quality.duplication_rules import gate_controls
from kamerton_quality.gate_registry import QualityComponent, load_quality_components
from kamerton_quality.manual_core import manual_core_mutations
from kamerton_quality.source_audit.source_audit_julia import RegisteredJuliaAudit
from kamerton_quality.source_audit.source_audit_rust import RegisteredRustAudit

from tools.quality.tests.checker_controls.cli_execution_support import (
    _command,
    script_launches,
    stub_minimal_coverage_execution,
)
from tools.quality.tests.coverage_core.coverage_core_test_support import install_decision
from tools.quality.tests.source_organization.source_budget_test_support import (
    component,
    prepare_integrity_source_fixture,
)

_INPUT_SHA256 = "a" * 64


def _integrity_observation() -> dict[str, object]:
    return {
        "source_commit": "c" * 40,
        "source_dirty": False,
        "build": {},
        "execution_scope": "full",
    }


def _write_pending(root: Path, command: dict[str, object], *, dotnet: bool = False) -> Path:
    directory = root / "build/coverage/evidence-pending" / _INPUT_SHA256
    directory.mkdir(parents=True)
    report = {
        "coverage_input_sha256": _INPUT_SHA256,
        "execution": {
            "self_verifying_command": {
                "argv": command["argv"],
                "expected_exit": command["expected_exit"],
                "id": command["id"],
                "observation_boundary": "outer coverage execute runner",
            }
        },
    }
    raw_path = directory / "python-coverage.json"
    report_path = directory / "coverage-report.json"
    raw_path.write_text("{}", encoding="utf-8")
    payloads = [report_path, raw_path]
    if dotnet:
        artifacts = [
            {"byte_count": 1, "path": path.as_posix(), "sha256": "b" * 64}
            for path in coverage_dotnet_build.consumed_paths(Path())
        ]
        receipt = coverage_dotnet_build.build_receipt_document(
            coverage_dotnet_build.BuildReceiptInputs(
                _INPUT_SHA256,
                ({"argv": ["restore"]}, {"argv": ["build"]}),
                (0, 0),
                artifacts,
                85,
                coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE,
                {"byte_count": 1, "path": "/trusted/dotnet", "sha256": "c" * 64},
            )
        )
        report["input_digests"] = {
            "dotnet_build_receipt": coverage_dotnet_build.portable_receipt(receipt),
            "dotnet_consumed_artifacts": artifacts,
            "dotnet_prebuild_input_sha256": _INPUT_SHA256,
        }
        receipt_bytes = canonical_json_bytes(receipt)
        report["local_attestations"] = {
            "dotnet_build_receipt": {
                "byte_count": len(receipt_bytes),
                "local": receipt["local"],
                "sha256": coverage_artifacts.sha256_bytes(receipt_bytes),
            }
        }
        dotnet_path = directory / "dotnet-coverlet.json"
        dotnet_path.write_text("{}", encoding="utf-8")
        payloads.append(dotnet_path)
        for name in coverage_dotnet_build.BUILD_EVIDENCE_NAMES:
            path = directory / name
            content = (
                canonical_json_bytes(receipt) if name.endswith("receipt.json") else b"fixture\n"
            )
            path.write_bytes(content)
            payloads.append(path)
    report_path.write_bytes(canonical_json_bytes(report))
    coverage_artifacts.write_sums(directory, payloads)
    return directory


def test_should_launch_no_child_when_coverage_preflight_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a coverage invocation whose preflight check will fail
    install_decision(tmp_path)
    launched: list[object] = []
    monkeypatch.setattr(
        coverage_execution,
        "load_coverage_decision",
        lambda *_args: (_ for _ in ()).throw(CoverageError("COV001_TAMPERED_DECISION", "fixture")),
    )
    script_launches(monkeypatch, lambda *args, **_kwargs: launched.append(args))
    arguments = argparse.Namespace(repository_root=tmp_path)
    # When: the coverage command runs
    with pytest.raises(CoverageError, match="COV001_TAMPERED_DECISION"):
        cli._run_execute(arguments)
    # Then: no child process is launched
    assert launched == []


def test_should_block_collection_when_prerequisite_receipt_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: coverage collection without its prerequisite receipt
    install_decision(tmp_path)
    monkeypatch.setattr(
        coverage_observations,
        "current_reuse_context",
        lambda _root, **_kwargs: {
            key: "a" * (40 if key.startswith("source_") else 64)
            for key in coverage_observations._REUSE_CONTEXT_FIELDS
        },
    )
    commands = [_command(f"prerequisite_{index}") for index in range(3)]
    commands.append(_command("python_coverage_erase"))
    decision = {
        "execution": {
            "commands": commands,
            "environment": {"overrides": {}, "remove": []},
        }
    }
    launched: list[tuple[str, ...]] = []
    stub_minimal_coverage_execution(
        monkeypatch,
        _INPUT_SHA256,
        decision,
        lambda *_args: (_ for _ in ()).throw(
            CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "fixture")
        ),
    )

    def _complete(argv: tuple[str, ...], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        launched.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    script_launches(monkeypatch, _complete)
    # When: collection preconditions are checked
    with pytest.raises(CoverageError, match="COV001_STALE_INTEGRITY_RECEIPT"):
        cli._run_execute(argparse.Namespace(repository_root=tmp_path))
    # Then: collection is blocked before execution
    # Independent prerequisites may launch in either order; retain exact multiplicity.
    expected = [tuple(cast(list[str], command["argv"])) for command in commands[:3]]
    assert sorted(launched) == sorted(expected)


def test_should_atomically_publish_when_outer_verify_exit_is_observed(tmp_path: Path) -> None:
    # Given: staged coverage evidence awaiting the outer verify exit
    command = _command("coverage_verify")
    pending = _write_pending(tmp_path, command)
    # When: the successful outer observation is recorded
    retained = cli._finalize_outer_observation(tmp_path, _INPUT_SHA256, command, 0)
    # Then: publication finalizes atomically
    assert retained == tmp_path / "build/coverage/results" / _INPUT_SHA256
    assert not pending.exists()
    report = json.loads((retained / "coverage-report.json").read_text(encoding="utf-8"))
    assert report["execution"]["self_verifying_command"]["observed_exit"] == 0


def test_should_accept_replay_when_outer_observation_is_already_final(tmp_path: Path) -> None:
    # Given: an outer observation already in its final state
    command = _command("coverage_verify")
    _write_pending(tmp_path, command)
    cli._finalize_outer_observation(tmp_path, _INPUT_SHA256, command, 0)
    # When: publication is replayed
    replay = cli._finalize_outer_observation(tmp_path, _INPUT_SHA256, command, 0)
    # Then: the final observation is accepted idempotently
    assert replay.is_dir()
    assert {path.name for path in replay.iterdir()} == {
        "SHA256SUMS",
        "coverage-report.json",
        "python-coverage.json",
    }


def test_should_finalize_nine_file_evidence_when_dotnet_is_active(tmp_path: Path) -> None:
    # Given: active .NET coverage with all nine required evidence files
    command = _command("coverage_verify")
    command["argv"] = ["verify", coverage_artifacts.DOTNET_CLI_INPUT]
    _write_pending(tmp_path, command, dotnet=True)
    # When: coverage publication finalizes
    retained = cli._finalize_outer_observation(tmp_path, _INPUT_SHA256, command, 0)
    # Then: the nine-file evidence bundle is retained
    expected_names = set(coverage_artifacts.DOTNET_EVIDENCE_NAMES)
    assert {path.name for path in retained.iterdir()} == expected_names
    coverage_artifacts.validate_evidence_directory(retained, True)


def test_should_default_mutation_receipt_when_output_is_omitted() -> None:
    # Given: a mutation command with no explicit receipt output path
    parser = cli.build_parser()
    # When: command arguments are parsed
    arguments = parser.parse_args(["mutate-checkers", "--require-complete"])
    # Then: the default mutation-receipt path is selected
    assert arguments.output == Path("build/quality/mutate-checkers.json")


@pytest.mark.parametrize("development", (False, True), ids=("full", "development"))
def test_should_route_integrity_commands_when_receipts_are_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, development: bool
) -> None:
    # Given: requests for each registered integrity-receipt command
    receipt = {"coverage_input_sha256": _INPUT_SHA256}
    modes: list[bool] = []

    def execute(
        _root: Path, _output: Path, _complete: bool, *, development: bool = False
    ) -> dict[str, str]:
        modes.append(development)
        return receipt

    monkeypatch.setattr(cli, "run_integrity_checks", execute)
    monkeypatch.setattr(cli, "run_mutations", execute)
    monkeypatch.setattr(cli, "run_mutation_probe", lambda *_args: 1)
    check_arguments = argparse.Namespace(
        repository_root=tmp_path,
        output=Path("check.json"),
        require_complete=True,
        command="check-tests",
        development=development,
    )
    mutation_arguments = argparse.Namespace(
        repository_root=tmp_path,
        output=Path("mutate.json"),
        require_complete=True,
        command="mutate-checkers",
        development=development,
    )
    probe_arguments = argparse.Namespace(
        repository_root=tmp_path,
        mutation_id="FIXTURE_MUTATION",
        fixture_root=Path("fixture"),
    )
    # When: the CLI routes the integrity commands
    exits = (
        cli._run_integrity(check_arguments),
        cli._run_integrity(mutation_arguments),
        cli._run_mutation_probe(probe_arguments),
    )
    # Then: each request reaches its matching receipt operation
    assert exits == (0, 0, 1)
    assert modes == [development, development]


def test_should_write_census_when_coverage_inputs_are_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: coverage inputs bound to an authenticated census destination
    arguments = cli.build_parser().parse_args(
        ["coverage", "census", "--repository-root", str(tmp_path), "--output", "census.json"]
    )
    captured: list[object] = []
    monkeypatch.setattr(
        cli,
        "coverage_input",
        lambda *_args: (_INPUT_SHA256, {"fixture": "b" * 64}, (), ()),
    )
    monkeypatch.setattr(cli, "write_census", lambda *args: captured.extend(args))
    # When: the census command executes
    exit_code = cli._run_census(arguments)
    # Then: the expected census document is written
    assert exit_code == 0
    assert captured[1] == _INPUT_SHA256


def test_should_execute_accounting_routes_when_required_flags_are_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the dependency inventory route with its required check flag present
    calls: list[str] = []
    monkeypatch.setattr(cli, "verify_dependency_inventory", lambda _root: calls.append("inventory"))
    monkeypatch.setattr(cli, "check_dependency_document", lambda _root: calls.append("document"))

    # When: the dependency inventory command executes
    observed = cli._run_dependency_inventory(
        argparse.Namespace(repository_root=tmp_path, check=True)
    )
    # Then: dependency integrity and the corresponding licence document are both checked
    assert observed == 0
    assert calls == ["inventory", "document"]


def _integrity_components(
    native_cut: tuple[str, ...], mojo_active: bool, julia_active: bool
) -> tuple[tuple[str, ...], tuple[QualityComponent, ...]]:
    """Literal complete C++ cut with its exact native, Mojo and Julia successors."""
    engine_ids = tuple(
        sorted(
            (
                "cpp_hip",
                "cpp_kokkos",
                "dotnet_educational",
                "dotnet_optimized",
                "python_triton",
                "rust_educational",
                *native_cut,
                *(("mojo",) if mojo_active else ()),
                *(("julia",) if julia_active else ()),
            )
        )
    )
    root = Path(__file__).resolve().parents[4]
    registered = {
        item.component_id: item
        for item in load_quality_components(root / "spec/quality-gates.json", root)
    }
    components = tuple(
        component("mojo", "mojo") if name == "mojo" else registered[name]
        for name in (
            "benchmark_tui",
            "canonical_reference",
            "docs_site",
            "hardware_limits_native",
            "quality_tools",
            "smoke_harness",
            *engine_ids,
        )
    )
    return engine_ids, components


def _stub_registered_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checker_controls, "run_control", lambda *_args: None)
    monkeypatch.setattr(decision_contract_checks, "run_control", lambda *_args: None)
    monkeypatch.setattr(manual_core_mutations, "run_control", lambda _root: None)
    monkeypatch.setattr(architecture_edges_mutations, "run_control", lambda _root: None)
    monkeypatch.setattr(
        "kamerton_quality.checker_controls.checker_mutations.run_reference_answer_control",
        lambda _root: "REF_ANSWER_CONTROL",
    )
    monkeypatch.setattr(gate_controls, "run_control", lambda _root: None)


@pytest.mark.parametrize("julia_active", (False, True), ids=("pre-julia", "julia"))
def test_should_write_integrity_receipt_when_all_controls_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    native_cut: tuple[str, ...],
    mojo_active: bool,
    julia_active: bool,
) -> None:
    # Given: Passing checker controls, source inputs, and a receipt destination.
    output_path = tmp_path / "check-tests.json"
    decision: dict[str, object] = {
        "denominator": {"python": {"production_roots": [], "test_roots": []}}
    }
    engine_ids, components = _integrity_components(native_cut, mojo_active, julia_active)
    prepare_integrity_source_fixture(tmp_path, components)
    assert {component.component_id for component in components} == {
        "benchmark_tui",
        "canonical_reference",
        "docs_site",
        "hardware_limits_native",
        "quality_tools",
        "smoke_harness",
        *engine_ids,
    }
    test_path = tmp_path / "test_fixture.py"
    test_path.write_text(
        "def test_should_pass_when_fixture_runs():\n"
        "    # Given: one fixture value\n    value_name = 1\n"
        "    # When: the fixture value is observed\n    observed_name = value_name\n"
        "    # Then: the observed fixture value is truthy\n    assert observed_name\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        checker_registry,
        "load_checker_registry",
        lambda _path: {"fixture": frozenset({"MUTATION"})},
    )
    monkeypatch.setattr(checker_registry, "validate_quality_registry", lambda *_args: components)
    monkeypatch.setattr(checker_registry, "load_json_object", lambda _path: decision)
    monkeypatch.setattr(checker_registry, "load_engine_ids", lambda _path: engine_ids)
    monkeypatch.setattr(checker_registry, "mojo_test_contract_findings", lambda _paths: ())
    monkeypatch.setattr(checker_registry, "cpp_test_paths", lambda *_args: ())
    monkeypatch.setattr(checker_registry, "julia_test_contract_findings", lambda _paths: ())
    monkeypatch.setattr(
        checker_registry,
        "audit_registered_julia",
        lambda *_args: RegisteredJuliaAudit(("julia",) if julia_active else (), (), ()),
    )
    monkeypatch.setattr(
        checker_registry,
        "audit_registered_csharp",
        lambda *_args: RegisteredCSharpAudit(None, (), (), ()),
    )
    monkeypatch.setattr(
        checker_registry, "audit_registered_rust", lambda *_args: RegisteredRustAudit(None, (), ())
    )
    monkeypatch.setattr(checker_registry, "audit_python_roots", lambda *_args: ())
    monkeypatch.setattr(checker_registry, "python_source_paths", lambda _roots: (test_path,))
    monkeypatch.setattr(checker_registry, "audit_shell_execution", lambda *_args: ())
    _stub_registered_controls(monkeypatch)
    monkeypatch.setattr(
        checker_controls,
        "integrity_input_fields",
        lambda *_args, **_kwargs: _integrity_observation(),
    )
    # When: The complete integrity-check workflow executes.
    receipt = checker_registry.run_integrity_checks(tmp_path, output_path, True)
    # Then: A passing integrity receipt is returned and persisted.
    assert receipt["status"] == "passed"
    controls = cast(dict[str, object], receipt["source_budget_controls"])
    assert set(cast(dict[str, object], controls["components"])) == {
        item.component_id for item in components
    }
    assert set(cast(dict[str, object], receipt["source_exceptions"])) == {
        item.component_id for item in components
    }
    assert output_path.read_bytes()
