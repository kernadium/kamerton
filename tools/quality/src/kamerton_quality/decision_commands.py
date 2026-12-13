"""Product-facing audits and common protected-decision schema checks."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from .coverage_core.coverage_gate import load_coverage_decision, write_canonical_json
from .coverage_execution.coverage_execution_commands import default_coverage_paths
from .csharp.audit import audit_registered_csharp
from .decision_contracts.decision_contract_checks import validate_supplemental_decisions
from .decision_contracts.decision_contract_spec import DECISION_IDS
from .decision_contracts.decision_contracts import (
    validate_bound_repository as validate_core_bound_repository,
)
from .decision_contracts.dotnet_design import validate_dotnet_package_layout
from .decision_contracts.numerics_profile_check import (
    register_commands as register_numerics_profile_command,
)
from .development.affected_routes import (
    register_commands as register_affected_routes_command,
)
from .engine_status import check_generated_engine_status
from .gate_registry import (
    RegistryError,
    load_engine_ids,
    load_json_object,
    validate_quality_registry,
)
from .language_verification import refactoring
from .source_audit.source_audit import audit_python_roots, python_source_paths
from .source_audit.source_audit_cpp import audit_registered_cpp, registered_cpp_suppressions
from .source_audit.source_audit_julia import audit_registered_julia
from .source_audit.source_audit_rust import audit_registered_rust
from .source_ownership.source_ownership import (
    classify_source_path,
    load_source_ownership,
    owner_for_path,
)

DOMAIN_COMMANDS = ("check-contracts", "check-source", "check-design")
GENERATE_COMMAND = "generate-contract-docs"
_ALL_DECISIONS = (*DECISION_IDS, "PRNG-001")
DOMAIN_BINDINGS = {
    "check-contracts": (
        _ALL_DECISIONS,
        ("decision_contracts",),
    ),
    "check-source": ((), ("source_audit", "source_ownership")),
    "check-design": ((), ("decision_contracts",)),
    "check-tests": (_ALL_DECISIONS, ("decision_contracts", "test_contract")),
    GENERATE_COMMAND: ((), ()),
    "mutate-checkers": ((), ("all_registered_checkers",)),
}


def validate_bound_repository(repository_root: Path) -> None:
    """Validate repository decision schemas and supplemental contract invariants."""

    validate_core_bound_repository(repository_root)
    validate_supplemental_decisions(repository_root)


def _run_source_domain(root: Path, *, development: bool = False) -> None:
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    denominator = cast(Mapping[str, object], decision["denominator"])
    python = cast(Mapping[str, object], denominator["python"])
    production = tuple(root / path for path in cast(list[str], python["production_roots"]))
    tests = tuple(root / path for path in cast(list[str], python["test_roots"]))
    engine_ids = load_engine_ids(root / "spec/engines.json")
    csharp = audit_registered_csharp(root, denominator, components, engine_ids)
    for suppression in csharp.suppressions:
        print(f"CSHARP_ADMITTED_SUPPRESSION: {suppression.render(root)}", file=sys.stderr)
    rust = audit_registered_rust(root, components)
    for rust_suppression in rust.suppressions:
        print(f"RUST_ADMITTED_SUPPRESSION: {rust_suppression.render(root)}", file=sys.stderr)
    for cpp_suppression in registered_cpp_suppressions(root, components):
        print(f"CPP_ADMITTED_SUPPRESSION: {cpp_suppression.render(root)}", file=sys.stderr)
    julia = audit_registered_julia(root, components)
    findings = (
        *audit_python_roots((*production, *tests), components[0].source_budgets),
        *csharp.findings,
        *rust.findings,
        *julia.findings,
        *audit_registered_cpp(root, components),
    )
    if findings:
        raise RegistryError(findings[0].render(root))
    ownership = load_source_ownership(root / "spec/source-ownership.json", engine_ids)
    for path in (*python_source_paths(production), *csharp.production_paths):
        owner_for_path(path.relative_to(root).as_posix(), ownership)
    julia_test_roots: list[str] = []
    if julia.component_ids:
        suspended = development and refactoring.load(root).any_suspended
        approved = decision if suspended else load_coverage_decision(default_coverage_paths(root))
        approved_denominator = cast(Mapping[str, object], approved["denominator"])
        julia_denominator = cast(Mapping[str, object], approved_denominator["julia"])
        julia_test_roots = cast(list[str], julia_denominator["test_roots"])
    for path in julia.source_paths:
        relative = path.relative_to(root).as_posix()
        # Only the selected COV test census is outside production ownership;
        # the complete Julia source-budget and behavior-test audits stay active.
        if classify_source_path(relative, (), julia_test_roots) != "test":
            owner_for_path(relative, ownership)


def _validate_command_arguments(arguments: argparse.Namespace, command: str) -> None:
    if command == GENERATE_COMMAND:
        if not cast(bool, arguments.check):
            raise RegistryError("generate-contract-docs requires --check")
    elif not cast(bool, arguments.require_complete):
        raise RegistryError(f"{command} requires --require-complete")
    if command == "check-design" and not cast(bool, arguments.before_engine):
        raise RegistryError("check-design requires --before-engine")
    expected_output = Path(f"build/quality/{command}.json")
    if cast(Path, arguments.output) != expected_output:
        raise RegistryError(f"{command} output differs from {expected_output.as_posix()}")


def _run_domain(arguments: argparse.Namespace, *, development: bool = False) -> None:
    root = cast(Path, arguments.repository_root).resolve()
    command = cast(str, arguments.command)
    _validate_command_arguments(arguments, command)
    decision_ids, checker_ids = DOMAIN_BINDINGS[command]
    if command == "check-contracts":
        validate_bound_repository(root)
    if command == "check-design":
        validate_dotnet_package_layout(root)
    if command == "check-source":
        if development:
            _run_source_domain(root, development=True)
        else:
            _run_source_domain(root)
    if command == GENERATE_COMMAND:
        check_generated_engine_status(root)
    receipt: Mapping[str, object] = {
        "command": command,
        "checker_ids": list(checker_ids),
        "decision_ids": list(decision_ids),
        "status": "passed",
    }
    write_canonical_json(root / cast(Path, arguments.output), receipt)


def _run(arguments: argparse.Namespace) -> int:
    _run_domain(arguments)
    return 0


def register_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    for command in (*DOMAIN_COMMANDS, GENERATE_COMMAND):
        parser = commands.add_parser(command)
        parser.add_argument("--repository-root", type=Path, default=Path())
        parser.add_argument("--output", type=Path, required=True)
        if command == GENERATE_COMMAND:
            parser.add_argument("--check", action="store_true")
        else:
            parser.add_argument("--require-complete", action="store_true")
        if command == "check-design":
            parser.add_argument("--before-engine", action="store_true")
        parser.set_defaults(handler=_run)
    register_numerics_profile_command(commands)
    register_affected_routes_command(commands)


def run_aggregate(repository_root: Path, *, development: bool = False) -> None:
    for command in (*DOMAIN_COMMANDS, GENERATE_COMMAND):
        namespace = argparse.Namespace(
            check=command == GENERATE_COMMAND,
            command=command,
            output=Path(f"build/quality/{command}.json"),
            repository_root=repository_root,
            require_complete=command != GENERATE_COMMAND,
            before_engine=command == "check-design",
        )
        if not development:
            _run(namespace)
            continue
        _run_domain(namespace, development=True)


__all__ = [
    "DOMAIN_BINDINGS",
    "DOMAIN_COMMANDS",
    "GENERATE_COMMAND",
    "register_commands",
    "run_aggregate",
]
