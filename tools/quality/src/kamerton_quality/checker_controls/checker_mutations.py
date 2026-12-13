"""Adjacent firing fixtures for protected quality and COV-001 checkers."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from kamerton_smoke.cli import ALL_RULE_IDS as SMOKE_RULE_IDS

from ..coverage_core import coverage_mutations
from ..coverage_core.coverage_gate import write_canonical_json
from ..csharp.audit import LINE_CHARACTERS, audit_csharp_file
from ..gate_registry import (
    REQUIRED_INTERPRETED_GATES,
    RegistryError,
    SourceBudgets,
    load_json_object,
    load_quality_components,
    validate_quality_registry,
)
from ..shell_tripwire import audit_shell_execution
from ..source_audit.source_audit import audit_python_file, package_getattr_findings
from ..source_audit.source_audit_julia import audit_julia_file, julia_quality_components
from ..source_audit.source_audit_rust import audit_rust_file
from ..source_audit.source_budget_controls import CEILINGS, require_checker_control

_SMOKE_NEGATIVE_COUNT = 29

_RUST_SOURCE_MUTATIONS = {
    "SOURCE_SUPPRESSION_FORBIDDEN": "#[allow(dead_code)]\nfn suppressed() {}\n",
}

_JULIA_SOURCE_CONTROL = (
    "struct AuditValue\n    value::Int\nend\nreadable_name(value_name) = value_name + 1\n"
)


def smoke_rule(repository_root: Path, mutation_id: str) -> str:
    result = subprocess.run(
        (
            sys.executable,
            "-m",
            "kamerton_smoke",
            "selftest",
            "--fixture-root",
            str(repository_root / "tests/conformance/bootstrap/fixtures"),
        ),
        check=False,
        capture_output=True,
        text=True,
        shell=False,
    )
    lines = result.stdout.splitlines()
    fired = frozenset(line.rpartition(":")[2] for line in lines if line.startswith("mutation="))
    exit_count = sum(line.startswith("observed_exit=") for line in lines)
    if result.returncode != 0 or fired != SMOKE_RULE_IDS or exit_count != _SMOKE_NEGATIVE_COUNT:
        return "NOT_REJECTED"
    return mutation_id if mutation_id in fired else "NOT_REJECTED"


def _copy_scaffold(repository_root: Path, directory: Path) -> None:
    for relative in (".github/workflows/quality.yml", "Makefile"):
        source = repository_root / relative
        destination = directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())


def _package_getattr_mutation(directory: Path) -> str:
    """Seed a package initializer with the rejected lazy-import __getattr__; the rule must fire."""

    initializer = directory / "seeded_package" / "__init__.py"
    initializer.parent.mkdir(parents=True, exist_ok=True)
    initializer.write_text(
        "def __getattr__(name: str) -> object:\n    raise AttributeError(name)\n", encoding="utf-8"
    )
    fired = any(
        item.rule_id == "SOURCE_PACKAGE_GETATTR" for item in package_getattr_findings(initializer)
    )
    return "SOURCE_PACKAGE_GETATTR" if fired else "NOT_REJECTED"


def _line_width_mutation(directory: Path) -> str:
    """A C# statement one character over the line limit, with no literal or URL to excuse it."""
    source_path = directory / "Mutation.cs"
    statement = "        var total = " + "first + " * 13 + "second;"
    statement += " " * (LINE_CHARACTERS + 1 - len(statement))
    source_path.write_text(
        f"namespace Mutation;\n\ninternal static class Holder\n{{\n{statement}x\n}}\n",
        encoding="utf-8",
    )
    findings = audit_csharp_file(source_path, SourceBudgets(450, 80, 300, 10))
    fired = any(item.rule_id == "SOURCE_LINE_WIDTH" for item in findings)
    return "SOURCE_LINE_WIDTH" if fired else "NOT_REJECTED"


def _source_mutation(mutation_id: str, directory: Path, *, julia_active: bool = False) -> str:
    if mutation_id == "SOURCE_PACKAGE_GETATTR":
        return _package_getattr_mutation(directory)
    if mutation_id == "SOURCE_LINE_WIDTH":
        return _line_width_mutation(directory)
    if mutation_id in CEILINGS:
        try:
            for language in ("python", "rust", "julia") if julia_active else ("python", "rust"):
                require_checker_control(
                    directory, language, mutation_id, SourceBudgets(450, 80, 300, 10)
                )
        except RegistryError:
            return "NOT_REJECTED"
        return mutation_id
    source_path = directory / "mutation.py"
    sources = {
        "SOURCE_SINGLE_CHARACTER_IDENTIFIER": "x = 1\n",
        "SOURCE_SUPPRESSION_FORBIDDEN": "value_name = 1  # noqa\n",
    }
    source_path.write_text(sources[mutation_id], encoding="utf-8")
    findings = audit_python_file(source_path, SourceBudgets(450, 80, 300, 10))
    python_fired = any(item.rule_id == mutation_id for item in findings)
    rust_source = _RUST_SOURCE_MUTATIONS.get(mutation_id)
    if rust_source is None:
        return mutation_id if python_fired else "NOT_REJECTED"
    rust_path = directory / "mutation.rs"
    rust_path.write_text(rust_source, encoding="utf-8")
    rust_findings = audit_rust_file(rust_path, SourceBudgets(450, 80, 300, 10))
    rust_fired = any(item.rule_id == mutation_id for item in rust_findings)
    return mutation_id if python_fired and rust_fired else "NOT_REJECTED"


def _quality_gate_mutation(directory: Path) -> str:
    registry_path = directory / "quality.json"
    document = {
        "components": [
            {
                "component_id": "fixture",
                "gates": {gate: [["python", "-V"]] for gate in ("format", "lint", "typecheck")},
                "kind": "interpreted",
                "path": ".",
                "source_budgets": {
                    "class_lines": 300,
                    "function_lines": 80,
                    "mccabe": 10,
                    "source_lines": 450,
                },
            }
        ],
        "required_interpreted_gates": sorted(REQUIRED_INTERPRETED_GATES),
    }
    write_canonical_json(registry_path, document)
    try:
        load_quality_components(registry_path, directory)
    except RegistryError:
        return "QUALITY_GATE_MISSING"
    return "NOT_REJECTED"


def _quality_gate_command_shape(directory: Path) -> str:
    registry_path = directory / "quality.json"
    document = {
        "components": [
            {
                "component_id": "fixture",
                "gates": {
                    gate: [["python", "-V"]] for gate in ("format", "lint", "test", "typecheck")
                },
                "kind": "interpreted",
                "path": ".",
                "source_budgets": {
                    "class_lines": 300,
                    "function_lines": 80,
                    "mccabe": 10,
                    "source_lines": 450,
                },
            }
        ],
        "required_interpreted_gates": sorted(REQUIRED_INTERPRETED_GATES),
    }
    component = cast(dict[str, object], cast(list[object], document["components"])[0])
    gates = cast(dict[str, object], component["gates"])
    gates["test"] = ["python", "-V"]
    write_canonical_json(registry_path, document)
    try:
        load_quality_components(registry_path, directory)
    except RegistryError:
        return "QUALITY_GATE_COMMAND_SHAPE"
    return "NOT_REJECTED"


def _quality_gate_drift(repository_root: Path, directory: Path) -> str:
    registry_path = directory / "quality.json"
    document = dict(load_json_object(repository_root / "spec/quality-gates.json"))
    component = cast(Mapping[str, object], cast(list[object], document["components"])[0])
    budgets = cast(dict[str, object], component["source_budgets"])
    budgets["mccabe"] = cast(int, budgets["mccabe"]) + 1
    write_canonical_json(registry_path, document)
    try:
        validate_quality_registry(registry_path, repository_root)
    except RegistryError:
        return "QUALITY_GATE_DRIFT"
    return "NOT_REJECTED"


def _shell_mutation(repository_root: Path, mutation_id: str, directory: Path) -> str:
    _copy_scaffold(repository_root, directory)
    workflow = directory / ".github/workflows/quality.yml"
    source_paths: tuple[Path, ...] = ()
    if mutation_id == "SHELL_WORKFLOW_ACTION":
        workflow.write_text(workflow.read_text().replace("actions/checkout@", "evil/action@"))
    elif mutation_id == "SHELL_EXECUTABLE_SOURCE":
        shell_path = directory / "docs/evil.sh"
        shell_path.parent.mkdir(parents=True)
        shell_path.write_text("true\n")
    elif mutation_id == "SHELL_PYTHON_FORBIDDEN":
        shell_path = directory / "shell.py"
        shell_path.write_text(
            "import subprocess\nsubprocess.run([], shell=True)\n", encoding="utf-8"
        )
        source_paths = (shell_path,)
    else:
        raise RegistryError(f"unknown shell integrity mutation: {mutation_id}")
    findings = audit_shell_execution(directory, source_paths)
    return mutation_id if any(item.rule_id == mutation_id for item in findings) else "NOT_REJECTED"


def execute_builtin_mutation(repository_root: Path, mutation_id: str, directory: Path) -> str:
    if mutation_id.startswith("SOURCE_"):
        components = (
            load_quality_components(repository_root / "spec/quality-gates.json", repository_root)
            if mutation_id in CEILINGS
            else ()
        )
        return _source_mutation(
            mutation_id, directory, julia_active=bool(julia_quality_components(components))
        )
    if mutation_id == "QUALITY_GATE_MISSING":
        return _quality_gate_mutation(directory)
    if mutation_id == "QUALITY_GATE_COMMAND_SHAPE":
        return _quality_gate_command_shape(directory)
    if mutation_id == "QUALITY_GATE_DRIFT":
        return _quality_gate_drift(repository_root, directory)
    if mutation_id.startswith("SHELL_"):
        return _shell_mutation(repository_root, mutation_id, directory)
    return coverage_mutations.execute_mutation(repository_root, mutation_id, directory)


def run_builtin_controls(repository_root: Path, temporary_path: Path) -> None:
    components = load_quality_components(
        repository_root / "spec/quality-gates.json", repository_root
    )
    source_path = temporary_path / "control.py"
    source_path.write_text(
        'NOTE = "# pragma: no cover"\n'
        "def readable_name(value_name: int) -> int:\n    return value_name + 1\n",
        encoding="utf-8",
    )
    if audit_python_file(source_path, SourceBudgets(450, 80, 300, 10)):
        raise RegistryError("source-audit clean control failed")
    rust_path = temporary_path / "control.rs"
    rust_path.write_text(
        "#[expect(\n"
        "    clippy::cast_precision_loss,\n"
        '    reason = "the fixture deliberately exercises the admitted fulfilled form"\n'
        ")]\n"
        "fn readable_name(value_name: u32) -> f32 { value_name as f32 }\n",
        encoding="utf-8",
    )
    if audit_rust_file(rust_path, SourceBudgets(450, 80, 300, 10)):
        raise RegistryError("Rust source-audit clean control failed")
    if julia_quality_components(components):
        julia_path = temporary_path / "control.jl"
        julia_path.write_text(_JULIA_SOURCE_CONTROL, encoding="utf-8")
        if audit_julia_file(julia_path, SourceBudgets(450, 80, 300, 10)):
            raise RegistryError("Julia source-audit clean control failed")
    if audit_shell_execution(repository_root, (source_path,)):
        raise RegistryError("shell-tripwire clean control failed")
    coverage_mutations.run_clean_control(repository_root, temporary_path)


def cleanup_mutation_fixtures(repository_root: Path) -> None:
    fixture_root = repository_root / "build/quality/mutations"
    if fixture_root.is_symlink():
        raise RegistryError("unsafe mutation fixture root")
    if fixture_root.is_dir():
        shutil.rmtree(fixture_root)


def probe_environment(repository_root: Path) -> dict[str, str]:
    """Build a child process environment resolving Python packages from repository_root."""
    root = repository_root.resolve(strict=True)
    return {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(
            str(root / relative)
            for relative in (
                "canonical-reference/src",
                "canonical-reference",
                "tools/quality/src",
                "tools/test-harness/src",
            )
        ),
    }


def run_mutation_subprocess(repository_root: Path, mutation_id: str) -> Mapping[str, object]:
    relative_fixture = Path("build/quality/mutations") / mutation_id.lower()
    fixture = repository_root / relative_fixture
    if fixture.is_symlink():
        raise RegistryError(f"unsafe mutation fixture root: {relative_fixture}")
    if fixture.exists():
        shutil.rmtree(fixture)
    argv = (
        ".venv/bin/python",
        "-m",
        "kamerton_quality",
        "mutation-probe",
        "--repository-root",
        ".",
        "--mutation-id",
        mutation_id,
        "--fixture-root",
        relative_fixture.as_posix(),
    )
    result = subprocess.run(
        argv,
        cwd=repository_root,
        env=probe_environment(repository_root),
        check=False,
        capture_output=True,
        text=True,
        shell=False,
    )
    return {
        "argv": list(argv),
        "mutation_id": mutation_id,
        "observed_exit": result.returncode,
        "stderr": result.stderr,
    }


REFERENCE_ANSWER_CHECKER_ID = "reference_answers"
REFERENCE_ANSWER_CONTROL_ID = "REF_ANSWER_CONTROL"
REFERENCE_ANSWER_MUTATION_IDS = frozenset(
    {
        "REF_ANSWER_DIRECTORY",
        "REF_ANSWER_DUPLICATE",
        "REF_ANSWER_FOLDER_DIGEST",
        "REF_ANSWER_FORMAT",
        "REF_ANSWER_IDENTITY",
        "REF_ANSWER_MISSING",
        "REF_ANSWER_PLAN_INVALID",
    }
)


def run_reference_answer_control(repository_root: Path) -> str:
    """Run the committed reference-answer positive control in a child with checkout PYTHONPATH."""
    root = repository_root.resolve(strict=True)
    result = subprocess.run(
        (
            sys.executable,
            "-m",
            "kamerton_quality.checker_controls.reference_answer_mutations",
            str(root),
        ),
        cwd=root,
        env=probe_environment(root),
        check=False,
        capture_output=True,
        text=True,
        shell=False,
    )
    output = result.stdout.strip()
    if result.returncode != 0 or output != REFERENCE_ANSWER_CONTROL_ID:
        detail = result.stderr.strip() or output or f"exit {result.returncode}"
        raise RegistryError(f"reference-answers clean control failed: {detail}")
    return output


def run_reference_answer_mutation(
    repository_root: Path, mutation_id: str, fixture_root: Path
) -> str:
    """Lazily import and run one committed reference-answer firing mutation."""
    module = importlib.import_module("kamerton_quality.checker_controls.reference_answer_mutations")
    return cast(str, module.run_mutation(repository_root, mutation_id, fixture_root))


__all__ = [
    "REFERENCE_ANSWER_CHECKER_ID",
    "REFERENCE_ANSWER_CONTROL_ID",
    "REFERENCE_ANSWER_MUTATION_IDS",
    "cleanup_mutation_fixtures",
    "execute_builtin_mutation",
    "probe_environment",
    "run_builtin_controls",
    "run_mutation_subprocess",
    "run_reference_answer_control",
    "run_reference_answer_mutation",
    "smoke_rule",
]
