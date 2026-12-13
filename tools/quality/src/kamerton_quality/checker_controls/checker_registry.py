"""Checker-registry completeness, test-form checks, and firing mutations."""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kamerton_smoke.cli import ALL_RULE_IDS as SMOKE_RULE_IDS

from ..architecture_edges import architecture_edges_mutations
from ..coverage_core import coverage_mutations
from ..coverage_core.coverage_gate import write_canonical_json
from ..coverage_execution.coverage_execution_commands import (
    default_coverage_paths as _coverage_arguments,
)
from ..coverage_julia import coverage_julia_mutations
from ..csharp.audit import audit_registered_csharp
from ..decision_contracts import decision_contract_checks
from ..duplication_rules import gate_controls as duplication_controls
from ..gate_registry import (
    QualityComponent,
    RegistryError,
    load_engine_ids,
    load_json_object,
    require_complete_component_census,
    validate_quality_registry,
)
from ..language_verification import refactoring
from ..manual_core import manual_core_mutations
from ..package_layouts.python_comparison_anchors import declared_comparison_anchor_ids
from ..registry_values import SourceFinding, finding_guidance
from ..shell_tripwire import ShellFinding, audit_shell_execution
from ..source_audit.mojo_source_audit import audit_mojo_family
from ..source_audit.source_audit import (
    audit_package_getattr,
    audit_python_roots,
    python_source_paths,
)
from ..source_audit.source_audit_cpp import audit_registered_cpp, registered_cpp_suppressions
from ..source_audit.source_audit_julia import audit_registered_julia
from ..source_audit.source_audit_lexical import csharp_test_contract_findings
from ..source_audit.source_audit_lexical import (
    python_test_contract_findings as _test_contract_findings,
)
from ..source_audit.source_audit_rust import audit_registered_rust
from ..source_audit.source_budget_controls import (
    component_exception_counts,
    require_source_budget_controls,
)
from ..test_contracts.cpp_test_contract import (
    cpp_test_contract_findings,
    cpp_test_paths,
    cpp_tolerance_annotations,
    run_test_contract_probe,
)
from ..test_contracts.julia_test_contract import julia_test_contract_findings, julia_test_paths
from ..test_contracts.julia_test_contract import mutation_fired as julia_mutation_fired
from ..test_contracts.julia_test_contract import run_clean_control as run_julia_control
from ..test_contracts.julia_test_contract import test_contract_active as _julia_test_contract_active
from ..test_contracts.mojo_test_contract import mojo_test_contract_findings, mojo_test_paths
from ..test_contracts.mutation_spec_test_contract import (
    CPP_TEST_MUTATION_SOURCES,
    CSHARP_TEST_MUTATION_SOURCES,
    RUST_TEST_MUTATION_SOURCES,
    TEST_MUTATION_SOURCES,
    require_clean_test_contract_controls,
)
from ..test_contracts.rust_test_contract import rust_test_contract_findings, rust_test_paths
from . import checker_controls, checker_mutations
from .checker_mutations import smoke_rule as _smoke_rule

_CHECKER_MUTATIONS: Mapping[str, frozenset[str]] = {
    "quality_gate_registry": frozenset(
        {"QUALITY_GATE_COMMAND_SHAPE", "QUALITY_GATE_DRIFT", "QUALITY_GATE_MISSING"}
    ),
    "source_audit": frozenset(
        {
            "SOURCE_MODULE_SIZE",
            "SOURCE_FUNCTION_SIZE",
            "SOURCE_CLASS_SIZE",
            "SOURCE_LINE_WIDTH",
            "SOURCE_COMPLEXITY",
            "SOURCE_SINGLE_CHARACTER_IDENTIFIER",
            "SOURCE_SUPPRESSION_FORBIDDEN",
            "SOURCE_PACKAGE_GETATTR",
        }
    ),
    "shell_tripwire": frozenset(
        {
            "SHELL_EXECUTABLE_SOURCE",
            "SHELL_PYTHON_FORBIDDEN",
            "SHELL_WORKFLOW_ACTION",
        }
    ),
    "smoke_harness": SMOKE_RULE_IDS,
    "coverage_gate": frozenset(
        {
            "COV001_ARCH_ARTIFACT_DESIGNATION_INVALID",
            "COV001_ARCH_ARTIFACT_SET_DRIFT",
            "COV001_BRANCH_DATA_MISSING",
            "COV001_CANONICAL_REFERENCE_BELOW",
            "COV001_COMMAND_FAILED",
            "COV001_COMPONENT_MASKED",
            *coverage_mutations.CPP_MUTATION_IDS,
            *coverage_mutations.DOTNET_MUTATION_IDS,
            *coverage_julia_mutations.MUTATION_IDS,
            *coverage_mutations.RUST_MUTATION_IDS,
            "COV001_DUPLICATE_OWNER",
            "COV001_EMPTY_DENOMINATOR",
            "COV001_ENGINE_MASKED",
            "COV001_ENGINE_REPORT_MISSING",
            "COV001_MISSING_SOURCE_REPORT",
            "COV001_INVALID_INPUT",
            "COV001_ROUNDING",
            "COV001_SOURCE_PRAGMA",
            "COV001_STALE_INTEGRITY_RECEIPT",
            "COV001_TAMPERED_RAW",
            "COV001_TAMPERED_CONFIGURATION",
            "COV001_TAMPERED_DECISION",
            "COV001_TOOL_VERSION",
            "COV001_UNBOUND_EXCLUSION",
            "COV001_UNCLASSIFIED_SOURCE",
            "COV001_ZERO_ENGINE_AFTER_ADMISSION",
        }
    ),
    "test_contract": frozenset(
        {
            "TEST_DUPLICATION",
            "TEST_GIVEN_WHEN_THEN",
            "TEST_NAME",
            "TEST_PARAMETER_IDS",
            "TEST_TOLERANCE_REASON",
        }
    ),
    "decision_contracts": decision_contract_checks.MUTATION_IDS,
    "manual_core": manual_core_mutations.MUTATION_IDS,
    architecture_edges_mutations.CHECKER_ID: architecture_edges_mutations.MUTATION_IDS,
    duplication_controls.CHECKER_ID: duplication_controls.MUTATION_IDS,
    checker_mutations.REFERENCE_ANSWER_CHECKER_ID: checker_mutations.REFERENCE_ANSWER_MUTATION_IDS,
    **checker_controls.MUTATION_IDS,
}
_CHECKER_CONTROLS: Mapping[str, str] = {
    "coverage_gate": "COV001_CONTROL",
    "quality_gate_registry": "QUALITY_GATE_REGISTRY_CONTROL",
    "shell_tripwire": "SHELL_TRIPWIRE_CONTROL",
    "smoke_harness": "SMOKE_CONTROL",
    "source_audit": "SOURCE_AUDIT_CONTROL",
    "test_contract": "TEST_CONTRACT_CONTROL",
    "decision_contracts": decision_contract_checks.CONTROL_ID,
    "manual_core": manual_core_mutations.CONTROL_ID,
    architecture_edges_mutations.CHECKER_ID: architecture_edges_mutations.CONTROL_ID,
    duplication_controls.CHECKER_ID: duplication_controls.CONTROL_ID,
    checker_mutations.REFERENCE_ANSWER_CHECKER_ID: checker_mutations.REFERENCE_ANSWER_CONTROL_ID,
    **checker_controls.CONTROL_IDS,
}


_ACTIVATION_TRIGGER_FIELDS = frozenset({"condition", "decision_id", "pointer", "revision"})


def _require_activation_trigger(raw: object) -> None:
    """A report-only checker names the condition that activates it and the decision it cites."""

    if not isinstance(raw, dict) or frozenset(raw) != _ACTIVATION_TRIGGER_FIELDS:
        raise RegistryError("activation trigger fields differ")
    trigger = cast(Mapping[str, object], raw)
    texts = (trigger["condition"], trigger["decision_id"], trigger["pointer"])
    if not all(isinstance(text, str) and text for text in texts):
        raise RegistryError("activation trigger text is invalid")
    if not cast(str, trigger["pointer"]).startswith("/"):
        raise RegistryError("activation trigger pointer is invalid")
    revision = trigger["revision"]
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        raise RegistryError("activation trigger revision is invalid")


def _parse_checker(raw_checker: object) -> tuple[str, str, frozenset[str]]:
    if not isinstance(raw_checker, dict):
        raise RegistryError("checker entry must be an object")
    checker = cast(Mapping[str, object], raw_checker)
    expected = frozenset({"checker_id", "control_id", "mutation_ids"})
    if frozenset(checker) - {"activation_trigger"} != expected:
        raise RegistryError("checker entry fields differ")
    if "activation_trigger" in checker:
        _require_activation_trigger(checker["activation_trigger"])
    checker_id = checker["checker_id"]
    control_id = checker["control_id"]
    mutation_ids = checker["mutation_ids"]
    if not isinstance(checker_id, str) or not isinstance(control_id, str):
        raise RegistryError("checker identifiers must be strings")
    if not isinstance(mutation_ids, list) or not all(
        isinstance(item, str) for item in mutation_ids
    ):
        raise RegistryError(f"{checker_id} mutation_ids must be a string array")
    values = cast(list[str], mutation_ids)
    if not values or len(values) != len(set(values)):
        raise RegistryError("mutation identifiers must be nonempty and unique")
    return checker_id, control_id, frozenset(values)


def load_checker_registry(path: Path) -> Mapping[str, frozenset[str]]:
    document = load_json_object(path)
    if frozenset(document) != frozenset({"checkers"}):
        raise RegistryError("checker registry fields differ")
    raw_checkers = document["checkers"]
    if not isinstance(raw_checkers, list) or not raw_checkers:
        raise RegistryError("checker registry must be nonempty")
    registered: dict[str, frozenset[str]] = {}
    controls: dict[str, str] = {}
    for raw_checker in raw_checkers:
        checker_id, control_id, mutation_ids = _parse_checker(raw_checker)
        if checker_id in registered or control_id in controls.values():
            raise RegistryError("checker or control identifier is duplicated")
        registered[checker_id] = mutation_ids
        controls[checker_id] = control_id
    all_mutations = [item for values in registered.values() for item in values]
    if len(all_mutations) != len(set(all_mutations)):
        raise RegistryError("mutation identifier is registered by multiple checkers")
    expected = dict(_CHECKER_MUTATIONS)
    engines_path = path.parent / "engines.json"
    if engines_path.is_file() and "julia" not in load_engine_ids(engines_path):
        expected["coverage_gate"] -= coverage_julia_mutations.MUTATION_IDS
    if registered != expected or controls != _CHECKER_CONTROLS:
        raise RegistryError("registered and exported checker/control/mutation sets differ")
    return registered


def _require_component_census(
    components: Sequence[QualityComponent],
    engines: tuple[str, ...],
    comparison_anchors: Sequence[str] = (),
) -> None:
    try:
        require_complete_component_census(
            components, engines, comparison_anchors=comparison_anchors
        )
    except RegistryError as error:
        raise RegistryError("quality component or engine census differs") from error


def _run_registered_controls(repository_root: Path, development: bool = False) -> None:
    for checker_id in sorted(checker_controls.CONTROL_IDS):
        if development and checker_id in checker_controls.FULL_MODE_ONLY_CONTROLS:
            continue
        checker_controls.run_control(repository_root, checker_id)
    decision_contract_checks.run_control(repository_root)
    manual_core_mutations.run_control(repository_root)
    architecture_edges_mutations.run_control(repository_root)
    checker_mutations.run_reference_answer_control(repository_root)
    duplication_controls.run_control(repository_root)


@dataclass(frozen=True, slots=True)
class IntegrityFindings:
    """Every finding of the source audits, the shell tripwire and the test contracts."""

    source: tuple[SourceFinding, ...]
    shell: tuple[ShellFinding, ...]
    tests: tuple[str, ...]
    test_file_count: int
    tolerance_annotations: tuple[str, ...] = ()
    suppressions: tuple[str, ...] = ()


INTEGRITY_LANGUAGES = frozenset({"python", "csharp", "rust", "cpp", "mojo", "julia"})


@dataclass(frozen=True, slots=True)
class _Inputs:
    root: Path
    components: Sequence[QualityComponent]
    engines: tuple[str, ...]
    denominator: Mapping[str, object]

    @property
    def python_roots(self) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        python = cast(Mapping[str, object], self.denominator["python"])
        return (
            tuple(self.root / str(root) for root in cast(list[str], python["production_roots"])),
            tuple(self.root / str(root) for root in cast(list[str], python["test_roots"])),
        )


def _python_findings(inputs: _Inputs) -> IntegrityFindings:
    production_roots, test_roots = inputs.python_roots
    budgets = inputs.components[0].source_budgets
    sources = python_source_paths((*production_roots, *test_roots))
    tests = python_source_paths(test_roots)
    return IntegrityFindings(
        (
            *audit_python_roots((*production_roots, *test_roots), budgets),
            *audit_package_getattr(inputs.root),
        ),
        tuple(audit_shell_execution(inputs.root, sources)),
        tuple(_test_contract_findings(tests)),
        len(tests),
    )


def _csharp_findings(inputs: _Inputs) -> IntegrityFindings:
    csharp = audit_registered_csharp(
        inputs.root, inputs.denominator, inputs.components, inputs.engines
    )
    tests = csharp_test_contract_findings(csharp.test_paths) if csharp.component_id else ()
    suppressions = tuple(
        f"CSHARP_ADMITTED_SUPPRESSION: {item.render(inputs.root)}" for item in csharp.suppressions
    )
    return IntegrityFindings(
        csharp.findings, (), tuple(tests), len(csharp.test_paths), (), suppressions
    )


def _rust_findings(inputs: _Inputs) -> IntegrityFindings:
    rust = audit_registered_rust(inputs.root, inputs.components)
    paths = rust_test_paths(rust.source_paths) if rust.component_id is not None else ()
    tests = rust_test_contract_findings(paths) if rust.component_id is not None else ()
    suppressions = tuple(
        f"RUST_ADMITTED_SUPPRESSION: {item.render(inputs.root)}" for item in rust.suppressions
    )
    return IntegrityFindings(rust.findings, (), tuple(tests), len(paths), (), suppressions)


def _cpp_findings(inputs: _Inputs) -> IntegrityFindings:
    paths = cpp_test_paths(inputs.root, tuple(item.component_id for item in inputs.components))
    tests = cpp_test_contract_findings(paths) if paths else ()
    annotations = (
        tuple(item.render(inputs.root) for item in cpp_tolerance_annotations(paths))
        if paths
        else ()
    )
    suppressions = tuple(
        f"CPP_ADMITTED_SUPPRESSION: {item.render(inputs.root)}"
        for item in registered_cpp_suppressions(inputs.root, inputs.components)
    )
    return IntegrityFindings(
        tuple(audit_registered_cpp(inputs.root, inputs.components)),
        (),
        tuple(tests),
        len(paths),
        annotations,
        suppressions,
    )


def _mojo_findings(inputs: _Inputs) -> IntegrityFindings:
    active = "mojo" in inputs.engines
    paths = mojo_test_paths(inputs.root, active)
    tests = mojo_test_contract_findings(paths) if active else ()
    budgets = inputs.components[0].source_budgets
    return IntegrityFindings(
        tuple(audit_mojo_family(inputs.root, budgets, active)), (), tuple(tests), len(paths)
    )


def _julia_findings(inputs: _Inputs) -> IntegrityFindings:
    julia = audit_registered_julia(inputs.root, inputs.components)
    paths = julia_test_paths(julia.source_paths) if julia.component_ids else ()
    tests = julia_test_contract_findings(paths) if julia.component_ids else ()
    return IntegrityFindings(julia.findings, (), tuple(tests), len(paths))


_LANGUAGE_FINDINGS = {
    "python": _python_findings,
    "csharp": _csharp_findings,
    "rust": _rust_findings,
    "julia": _julia_findings,
    "cpp": _cpp_findings,
    "mojo": _mojo_findings,
}


def collect_integrity_findings(
    repository_root: Path,
    components: Sequence[QualityComponent],
    engines: tuple[str, ...],
    decision: Mapping[str, object],
    languages: frozenset[str] = INTEGRITY_LANGUAGES,
) -> IntegrityFindings:
    """Run the source audits and the test-contract checks of the named languages over the tree."""
    inputs = _Inputs(
        repository_root, components, engines, cast(Mapping[str, object], decision["denominator"])
    )
    parts = [finder(inputs) for name, finder in _LANGUAGE_FINDINGS.items() if name in languages]
    return IntegrityFindings(
        tuple(item for part in parts for item in part.source),
        tuple(item for part in parts for item in part.shell),
        tuple(item for part in parts for item in part.tests),
        sum(part.test_file_count for part in parts),
        tuple(item for part in parts for item in part.tolerance_annotations),
        tuple(item for part in parts for item in part.suppressions),
    )


def run_integrity_checks(
    repository_root: Path, output_path: Path, require_complete: bool, *, development: bool = False
) -> Mapping[str, object]:
    paths = _coverage_arguments(repository_root)
    registry = load_checker_registry(paths.checker_registry_path)
    components = validate_quality_registry(paths.quality_registry_path, repository_root)
    engines = load_engine_ids(paths.engine_registry_path)
    if require_complete:
        _require_component_census(
            components,
            engines,
            declared_comparison_anchor_ids(repository_root, engines),
        )
    decision = load_json_object(paths.decision_path)
    suspended = refactoring.integrity_suspended(repository_root, decision, development=development)
    findings = collect_integrity_findings(repository_root, components, engines, decision)
    for annotation in findings.tolerance_annotations:
        print(f"TEST_TOLERANCE_ANNOTATION: {annotation}", file=sys.stderr)
    for suppression in findings.suppressions:
        print(suppression, file=sys.stderr)
    if findings.source:
        raise RegistryError(findings.source[0].render(repository_root))
    if findings.shell:
        raise RegistryError(findings.shell[0].render(repository_root))
    if findings.tests:
        raise RegistryError(findings.tests[0] + ". " + finding_guidance("TEST_CONTRACT"))
    _run_registered_controls(repository_root, development)
    source_controls = require_source_budget_controls(repository_root, components)
    receipt: Mapping[str, object] = {
        "checker_ids": sorted(
            registry.keys()
            - (checker_controls.FULL_MODE_ONLY_CONTROLS if development else frozenset())
            - ({"coverage_gate"} if suspended else set())
        ),
        **checker_controls.integrity_input_fields(repository_root, development=development),
        "source_budget_controls": source_controls,
        "source_exceptions": component_exception_counts(repository_root, components),
        "status": "passed",
        **refactoring.integrity_fields(suspended),
        "test_file_count": findings.test_file_count,
    }
    write_canonical_json(output_path, receipt)
    return receipt


def run_mutations(
    repository_root: Path, output_path: Path, require_complete: bool, *, development: bool = False
) -> Mapping[str, object]:
    if development and refactoring.load(repository_root).any_suspended:
        raise RegistryError(
            "development mutation sweep unavailable while coverage is suspended; "
            "ordinary language verification remains available"
        )
    paths = _coverage_arguments(repository_root)
    registry = load_checker_registry(paths.checker_registry_path)
    observations: dict[str, Mapping[str, object]] = {}
    with tempfile.TemporaryDirectory(prefix="kamerton-quality-mutations-") as temporary:
        temporary_path = Path(temporary)
        controls = _run_clean_controls(repository_root, temporary_path, development)
        for mutation_id in sorted(set().union(*registry.values())):
            observations[mutation_id] = checker_mutations.run_mutation_subprocess(
                repository_root, mutation_id
            )
    checker_mutations.cleanup_mutation_fixtures(repository_root)
    failures = [
        mutation_id
        for mutation_id, observation in observations.items()
        if observation["observed_exit"] != 1 or observation["stderr"] != f"{mutation_id}\n"
    ]
    if failures or (require_complete and set(observations) != set().union(*registry.values())):
        first_observation = observations[failures[0]] if failures else None
        raise RegistryError(
            f"checker mutations did not fire: {failures}; first observation: {first_observation!r}"
        )
    receipt: Mapping[str, object] = {
        **checker_controls.integrity_input_fields(repository_root, development=development),
        "executed_control_ids": list(controls),
        "executed_mutation_ids": sorted(observations),
        "mutations": observations,
        "status": "passed",
    }
    write_canonical_json(output_path, receipt)
    return receipt


def _mutation_runner(mutation_id: str) -> Callable[[Path, str, Path], str] | None:
    """The module that owns this mutation and runs it on copied inputs, if one does."""
    runners: tuple[tuple[frozenset[str], Callable[[Path, str, Path], str]], ...] = (
        (frozenset().union(*checker_controls.MUTATION_IDS.values()), checker_controls.run_mutation),
        (decision_contract_checks.MUTATION_IDS, decision_contract_checks.run_mutation),
        (manual_core_mutations.MUTATION_IDS, manual_core_mutations.run_mutation),
        (duplication_controls.MUTATION_IDS, duplication_controls.run_mutation),
        (architecture_edges_mutations.MUTATION_IDS, architecture_edges_mutations.run_mutation),
        (
            checker_mutations.REFERENCE_ANSWER_MUTATION_IDS,
            checker_mutations.run_reference_answer_mutation,
        ),
    )
    return next((runner for owned, runner in runners if mutation_id in owned), None)


def run_mutation_probe(repository_root: Path, mutation_id: str, fixture_root: Path) -> int:
    registry = load_checker_registry(repository_root / "spec/checker-registry.json")
    registered = set().union(*registry.values())
    fixture_root.mkdir(parents=True, exist_ok=False)
    if mutation_id not in registered:
        raise RegistryError(f"unknown mutation ID: {mutation_id}")
    if mutation_id in SMOKE_RULE_IDS:
        reported = _smoke_rule(repository_root, mutation_id)
    elif mutation_id.startswith("TEST_"):
        reported = _test_contract_mutation(
            mutation_id, fixture_root, julia_active=_julia_test_contract_active(repository_root)
        )
    elif (runner := _mutation_runner(mutation_id)) is not None:
        reported = runner(repository_root, mutation_id, fixture_root)
    else:
        reported = checker_mutations.execute_builtin_mutation(
            repository_root, mutation_id, fixture_root
        )
    if reported != mutation_id:
        raise RegistryError(f"mutation {mutation_id} reported {reported}")
    print(mutation_id, file=sys.stderr)
    return 1


def _test_contract_mutation(
    mutation_id: str, fixture_root: Path, *, julia_active: bool = False
) -> str:
    test_path = fixture_root / "test_mutation.py"
    test_path.write_text(TEST_MUTATION_SOURCES[mutation_id], encoding="utf-8")
    findings = _test_contract_findings((test_path,))
    python_fired = bool(findings) and all(item.endswith(f": {mutation_id}") for item in findings)
    csharp_fired = True
    if mutation_id in CSHARP_TEST_MUTATION_SOURCES:
        csharp_path = fixture_root / "MutationTests.cs"
        csharp_path.write_text(CSHARP_TEST_MUTATION_SOURCES[mutation_id], encoding="utf-8")
        csharp_findings = csharp_test_contract_findings((csharp_path,))
        csharp_fired = bool(csharp_findings) and all(
            item.endswith(f": {mutation_id}") for item in csharp_findings
        )
    rust_path = fixture_root / "mutation.rs"
    rust_path.write_text(RUST_TEST_MUTATION_SOURCES[mutation_id], encoding="utf-8")
    rust_findings = rust_test_contract_findings((rust_path,))
    rust_fired = bool(rust_findings) and all(
        item.endswith(f": {mutation_id}") for item in rust_findings
    )
    cpp_fired = run_test_contract_probe(
        mutation_id, fixture_root, CPP_TEST_MUTATION_SOURCES[mutation_id]
    )
    julia_fired = not julia_active or julia_mutation_fired(mutation_id, fixture_root)
    return (
        mutation_id
        if python_fired and csharp_fired and rust_fired and cpp_fired and julia_fired
        else "NOT_REJECTED"
    )


def _run_clean_controls(
    repository_root: Path, temporary_path: Path, development: bool = False
) -> tuple[str, ...]:
    checker_mutations.run_builtin_controls(repository_root, temporary_path)
    require_clean_test_contract_controls(temporary_path)
    if _julia_test_contract_active(repository_root):
        run_julia_control(temporary_path)
    if _smoke_rule(repository_root, min(SMOKE_RULE_IDS)) == "NOT_REJECTED":
        raise RegistryError("smoke clean control failed")
    _run_registered_controls(repository_root, development)
    skipped = checker_controls.FULL_MODE_ONLY_CONTROLS if development else frozenset()
    return tuple(sorted(value for name, value in _CHECKER_CONTROLS.items() if name not in skipped))
