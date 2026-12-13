from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

from . import decision_commands, execution_resources, fail_fast, resource_classification
from .architecture_edges import architecture_edges as _architecture_edges
from .checker_controls.checker_registry import (
    run_integrity_checks,
    run_mutation_probe,
    run_mutations,
)
from .coverage_core import coverage_artifacts
from .coverage_core.coverage_floor_report import stating
from .coverage_core.coverage_gate import (
    CoverageError,
    CoveragePaths,
    coverage_input,
    load_coverage_decision,
    write_census,
)
from .coverage_cpp import coverage_cpp, coverage_cpp_input
from .coverage_dotnet import coverage_dotnet_build
from .coverage_evidence.coverage_evidence import RetentionRequest, verify_and_retain
from .coverage_execution import coverage_environment, coverage_execution
from .coverage_execution.coverage_execution_commands import repository_paths as _repository_paths
from .coverage_julia import coverage_julia_input
from .coverage_rust import coverage_rust, coverage_rust_environment, coverage_rust_input
from .dependencies import third_party_document
from .dependencies.dependency_inventory import (
    check_dependency_document,
    verify_dependency_inventory,
)
from .gate_registry import (
    PRE_PUSH,
    CoveredTests,
    GateRecording,
    RegistryError,
    load_engine_ids,
    load_json_object,
    require_comparison_ref,
    require_complete_component_census,
    run_registered_gates,
    run_source_tree_checks,
    validate_quality_registry,
)
from .gate_registry import add_registry_paths as _add_registry_paths
from .gate_registry import add_repository as _add_repository
from .language_verification import release as _release
from .language_verification.cli import development, register
from .manual_core import manual_core
from .package_layouts.python_comparison_anchors import declared_comparison_anchor_ids
from .registry_values import add_accounting_commands as _add_accounting_commands

architecture_edges = _architecture_edges
_execution_receipt = coverage_execution.execution_receipt
_finalize_outer_observation = coverage_execution.finalize_outer_observation
_raw_coverage_binding = coverage_execution.raw_coverage_binding
_validate_execution_prerequisites = coverage_execution.validate_execution_prerequisites


def _check_logs(root: Path, arguments: argparse.Namespace) -> Path:
    """Release keeps command logs in its report folder; other checks get a fresh folder.

    The release's coverage stage logs into coverage-command-logs in the same report folder.
    """
    release_output = getattr(arguments, "release_output", None)
    if release_output is None:
        logs = execution_resources.fresh_log_directory(root, "check")
    else:
        logs = root / cast(Path, release_output) / "command-logs"
        logs.mkdir()
    print(f"per-command logs: {logs}", file=sys.stderr)
    return logs


def _record_check_early_stop(
    early: Mapping[str, object] | None, sink: list[Mapping[str, object]] | None
) -> None:
    if early is None:
        return
    if sink is not None:
        sink.append(early)
    fail_fast.publish_early_stop(early)


def _execute_check(
    arguments: argparse.Namespace,
    covered: CoveredTests | None = None,
    early_stop: list[Mapping[str, object]] | None = None,
) -> tuple[bool, int]:
    root = cast(Path, arguments.repository_root).resolve()
    resource_classification.worker_count()  # invalid lane settings refuse before launch
    comparison_ref = require_comparison_ref(getattr(arguments, "comparison_ref", None))
    registry_path = root / "spec/quality-gates.json"
    components = validate_quality_registry(registry_path, root)
    engines = load_engine_ids(root / "spec/engines.json")
    if cast(bool, arguments.require_complete):
        require_complete_component_census(
            components,
            engines,
            comparison_anchors=declared_comparison_anchor_ids(root, engines),
        )
    stop_early = bool(getattr(arguments, "fail_fast", False))
    is_release = getattr(arguments, "release_output", None) is not None
    total_rows = fail_fast.component_row_count(components, pre_push=is_release)
    with fail_fast.ending_commands_on_interrupt(stop_early):
        source_checks_passed = run_source_tree_checks(
            root, manual_core.check_manual_core, comparison_ref
        )
        if stop_early and not source_checks_passed:
            _record_check_early_stop(
                fail_fast.early_stop_document("source_tree_checks", total_rows), early_stop
            )
            return False, len(components)
        architecture_passed = architecture_edges.run_gate(root)
        if stop_early and not architecture_passed:
            _record_check_early_stop(
                fail_fast.early_stop_document("architecture_edges", total_rows), early_stop
            )
            return False, len(components)
        cargo_inputs = coverage_rust_environment.registered_gate_inputs(
            root, components, os.environ, is_release
        )
        comparison = PRE_PUSH if is_release else comparison_ref
        observed_rows: list[dict[str, object]] = []

        capture_ordinary = _release.is_capturing_ordinary_commands()

        def observe_row(row: object, observation: Mapping[str, object]) -> None:
            entry: dict[str, object] = {
                "component_id": getattr(getattr(row, "component", None), "component_id", ""),
                "gate_id": getattr(row, "gate", ""),
                "command_index": getattr(row, "index", 0),
                "argv": list(getattr(row, "argv", ())),
                **observation,
            }
            observed_rows.append(entry)
            _release.record_ordinary_command(entry)

        recording = GateRecording(
            _check_logs(root, arguments),
            observe=observe_row if (stop_early or capture_ordinary) else None,
            covered=covered,
            fail_fast=stop_early,
        )
        gates_passed = run_registered_gates(
            root, components, cargo_inputs, comparison, recording=recording
        )
        passed = gates_passed and source_checks_passed and architecture_passed
        if stop_early and not passed:
            _record_check_early_stop(
                fail_fast.summarize_observed_gate_rows(observed_rows), early_stop
            )
            return False, len(components)
        verify_dependency_inventory(root)
        check_dependency_document(root)
        return passed, len(components)


def _run_check(arguments: argparse.Namespace) -> int:
    if getattr(arguments, "development", False):
        return development(arguments)
    early_stop: list[Mapping[str, object]] = []
    passed, component_count = _execute_check(arguments, early_stop=early_stop)
    if early_stop:
        print(str(early_stop[-1]["summary"]), file=sys.stderr)
        return 1
    print(f"quality registry executed: {component_count} component(s)")
    return 0 if passed else 1


def _run_ci_check(arguments: argparse.Namespace) -> int:
    early_stop: list[Mapping[str, object]] = []
    passed, component_count = _execute_check(arguments, early_stop=early_stop)
    if not passed:
        if early_stop:
            print(str(early_stop[-1]["summary"]), file=sys.stderr)
        return 1
    print(f"quality registry executed: {component_count} component(s)")
    return 0


def _run_integrity(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    output = root / cast(Path, arguments.output)
    kind = "mutations" if arguments.command == "mutate-checkers" else "integrity"
    execute = run_mutations if kind == "mutations" else run_integrity_checks
    receipt = execute(
        root, output, cast(bool, arguments.require_complete), development=arguments.development
    )
    identity = receipt.get("coverage_input_sha256", "development (coverage not run)")
    print(f"checker {kind} passed: {identity}")
    return 0


def _run_manual_core(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    result = manual_core.check_manual_core(root)
    if result.status != "passed":
        for finding in result.findings:
            print(f"{finding.rule_id} {finding.subject}: {finding.message}", file=sys.stderr)
        return 1
    families = ",".join(result.family_ids)
    print(f"manual-core passed: families={families} sha256={result.scope_registry_sha256}")
    return 0


def _run_mutation_probe(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    return run_mutation_probe(
        root,
        cast(str, arguments.mutation_id),
        cast(Path, arguments.fixture_root),
    )


def _run_census(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    paths = _repository_paths(arguments)
    input_sha256, digests, production, tests = coverage_input(root, paths)
    write_census(root / cast(Path, arguments.output), input_sha256, digests, production, tests)
    print(f"coverage census passed: {input_sha256}")
    return 0


def _state_floor(line: str) -> None:
    """Write one judged coverage figure to the log before the gate decides."""

    print(line, flush=True)


def _verify_commands(
    execution: Mapping[str, object],
    engines: Sequence[str],
    component_ids: Sequence[str],
    canonical_suite_active: bool,
) -> tuple[Mapping[str, object], ...]:
    """Prepare the verify command exactly as the executor ran it, including the C++ export."""

    try:
        commands = coverage_cpp_input.with_cpp_commands(
            coverage_rust_input.active_commands(
                execution, engines, coverage_rust_input.is_active(component_ids)
            ),
            execution,
            coverage_cpp_input.is_active(component_ids),
            multi_engine="cpp_kokkos" in engines,
            diagnostics_active="hardware_limits_native" in component_ids,
        )
        commands = coverage_julia_input.with_julia_commands(commands, execution, engines)
    except coverage_artifacts.CoverageArtifactError as error:
        raise CoverageError(error.rule_id, str(error)) from error
    if coverage_rust_input.canonical_suite_active(commands) != canonical_suite_active:
        raise CoverageError("COV001_INVALID_INPUT", "coverage input list differs")
    return commands


def _cpp_verification_input(
    root: Path,
    paths: CoveragePaths,
    decision: Mapping[str, object],
    identities: tuple[Sequence[str], Sequence[str], Mapping[str, object]],
) -> coverage_cpp_input.CppVerificationInput:
    component_ids, engines, digests = identities
    active = coverage_cpp_input.is_active(component_ids)
    toolchain = cast(Mapping[str, object], decision.get("toolchain", {})).get("cpp")
    if active and not isinstance(toolchain, dict):
        raise CoverageError("COV001_INVALID_INPUT", "toolchain.cpp is absent")
    return coverage_cpp_input.CppVerificationInput(
        root,
        root / coverage_cpp.CPP_RAW_PATH if active else None,
        paths.source_ownership_path,
        component_ids,
        engines,
        digests,
        cast(Mapping[str, object], toolchain) if active else None,
    )


def _run_verify(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    paths = _repository_paths(arguments)
    input_sha256, digests, production, _tests = coverage_input(root, paths)
    census = load_json_object(root / cast(Path, arguments.census))
    if census.get("coverage_input_sha256") != input_sha256:
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "census input differs")
    engines = load_engine_ids(paths.engine_registry_path, repository_root=root)
    dotnet_active = "dotnet_educational" in engines
    component_ids = coverage_rust_input.load_component_ids(root, paths.quality_registry_path)
    rust_active = coverage_rust_input.is_active(component_ids)
    inputs = tuple(cast(list[str], arguments.input))
    canonical_suite_active = coverage_artifacts.PYTHON_CANONICAL_SUITE_CLI_INPUT in inputs
    expected_inputs = coverage_cpp_input.expected_cli_inputs(
        coverage_rust_input.expected_cli_inputs(dotnet_active, rust_active, canonical_suite_active),
        coverage_cpp_input.is_active(component_ids),
    )
    if inputs != coverage_julia_input.expected_cli_inputs(expected_inputs, engines):
        raise CoverageError("COV001_INVALID_INPUT", "coverage input list differs")
    raw_path = root / coverage_artifacts.PYTHON_RAW_PATH
    decision = load_json_object(paths.decision_path)
    execution = cast(Mapping[str, object], decision["execution"])
    commands = _verify_commands(execution, engines, component_ids, canonical_suite_active)
    with stating(_state_floor):
        directory = verify_and_retain(
            RetentionRequest(
                root,
                raw_path,
                root / cast(Path, arguments.output_root),
                input_sha256,
                digests,
                production,
                engines,
                root / cast(Path, arguments.checker_receipt),
                root / cast(Path, arguments.mutation_receipt),
                root / "build/coverage/execution-observations.json",
                dotnet_raw_path=(
                    root / coverage_artifacts.DOTNET_RAW_PATH if dotnet_active else None
                ),
                commands=commands,
                rust_input=coverage_rust_input.RustVerificationInput(
                    root,
                    root / coverage_rust.RUST_RAW_PATH if rust_active else None,
                    paths.source_ownership_path,
                    component_ids,
                    engines,
                    digests,
                ),
                canonical_suite_raw_path=(
                    root / coverage_artifacts.PYTHON_CANONICAL_SUITE_RAW_PATH
                    if canonical_suite_active
                    else None
                ),
                cpp_input=_cpp_verification_input(
                    root, paths, decision, (component_ids, engines, digests)
                ),
                julia_input=coverage_julia_input.verification_input(
                    root, paths.source_ownership_path, engines, digests, decision
                ),
            )
        )
    print(f"coverage evidence passed: {directory.relative_to(root)}", flush=True)
    return 0


def _run_execute(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    resource_classification.worker_count()  # invalid lane settings refuse before launch
    return coverage_execution.run_execute(root)


def _run_coverage_activate(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    decision = load_coverage_decision(coverage_execution.default_coverage_paths(root))
    execution = decision.get("execution")
    if not isinstance(execution, dict):
        raise CoverageError("COV001_INVALID_INPUT", "coverage execution is not an object")
    host = coverage_environment.resolve_dotnet_host(os.environ)
    activated = coverage_environment.prime_dotnet_cache(root, execution, os.environ, host)
    coverage_dotnet_build.stage_coverlet(root, execution, activated.global_packages)
    staged = coverage_dotnet_build.staged_coverlet_path(root).relative_to(root)
    print(f"coverage activation passed: {staged.as_posix()}")
    return 0


def _run_dependency_inventory(arguments: argparse.Namespace) -> int:
    if not cast(bool, arguments.check):
        raise RegistryError("inventory-dependencies requires --check")
    root = cast(Path, arguments.repository_root).resolve()
    verify_dependency_inventory(root)
    check_dependency_document(root)
    print("dependency inventory passed")
    return 0


def _add_integrity_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    check = commands.add_parser("check")
    _add_repository(check)
    check.add_argument("--require-complete", action="store_true")
    check.add_argument(
        "--comparison-ref", help="actual PR/branch base; no implicit accepted baseline"
    )
    check.add_argument("--development", action="store_true")
    check.add_argument("--development-state", type=Path)
    check.add_argument("--development-output", type=Path)
    check.add_argument("--fail-fast", action="store_true")
    check.set_defaults(handler=_run_check)
    ci_check = commands.add_parser("check-ci")
    _add_repository(ci_check)
    ci_check.add_argument("--require-complete", action="store_true")
    ci_check.add_argument("--comparison-ref", help="actual reviewed change base")
    ci_check.add_argument("--fail-fast", action="store_true")
    ci_check.set_defaults(handler=_run_ci_check)
    manual = commands.add_parser("check-manual-core")
    _add_repository(manual)
    manual.set_defaults(handler=_run_manual_core)
    check_tests = commands.add_parser("check-tests")
    _add_repository(check_tests)
    _add_registry_paths(check_tests)
    check_tests.add_argument("--output", type=Path, required=True)
    mutate = commands.add_parser("mutate-checkers")
    _add_repository(mutate)
    _add_registry_paths(mutate)
    mutate.add_argument("--output", type=Path, default=Path("build/quality/mutate-checkers.json"))
    for integrity in (check_tests, mutate):
        integrity.add_argument("--require-complete", action="store_true")
        integrity.add_argument("--development", action="store_true")
        integrity.set_defaults(handler=_run_integrity)
    probe = commands.add_parser("mutation-probe")
    _add_repository(probe)
    probe.add_argument("--mutation-id", required=True)
    probe.add_argument("--fixture-root", type=Path, required=True)
    probe.set_defaults(handler=_run_mutation_probe)


def _add_coverage_command(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    coverage = commands.add_parser("coverage")
    coverage_commands = coverage.add_subparsers(dest="coverage_command", required=True)
    census = coverage_commands.add_parser("census")
    _add_repository(census)
    _add_registry_paths(census)
    census.add_argument("--output", type=Path, required=True)
    census.set_defaults(handler=_run_census)
    verify = coverage_commands.add_parser("verify")
    _add_repository(verify)
    _add_registry_paths(verify)
    verify.add_argument("--census", type=Path, required=True)
    verify.add_argument("--checker-receipt", type=Path, required=True)
    verify.add_argument("--mutation-receipt", type=Path, required=True)
    verify.add_argument("--input", action="append", required=True)
    verify.add_argument("--output-root", type=Path, required=True)
    verify.set_defaults(handler=_run_verify)
    execute = coverage_commands.add_parser("execute")
    _add_repository(execute)
    execute.set_defaults(handler=_run_execute)
    activate = coverage_commands.add_parser("activate")
    _add_repository(activate)
    activate.set_defaults(handler=_run_coverage_activate)


def _run_stage_test_tools(arguments: argparse.Namespace) -> int:
    """Record the resolved hosts (git, and Julia when installed) that closed test children use."""
    root = cast(Path, arguments.repository_root).resolve()
    coverage_environment.stage_test_git_executable(
        root, os.environ, include_rust=cast(bool, arguments.include_rust)
    )
    return 0


def _add_test_tools_command(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    stage = commands.add_parser(
        "stage-test-tools", help="record the test tool hosts for closed test children"
    )
    _add_repository(stage)
    stage.add_argument(
        "--include-rust",
        action="store_true",
        help="also record the Cargo and Rustup hosts the Rust fixture tests use",
    )
    stage.set_defaults(handler=_run_stage_test_tools)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kamerton-quality", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    _add_integrity_commands(commands)
    _add_coverage_command(commands)
    _add_test_tools_command(commands)
    _add_accounting_commands(commands, _run_dependency_inventory)
    decision_commands.register_commands(commands)
    architecture_edges.register_commands(commands)
    third_party_document.register_commands(commands)
    register(commands, lambda arguments, covered: _execute_check(arguments, covered)[0])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        handler = cast(Callable[[argparse.Namespace], int], arguments.handler)
        return handler(arguments)
    except (CoverageError, OSError, RegistryError, ValueError) as error:
        print(f"quality gate failed: {error}", file=sys.stderr)
        return 1
