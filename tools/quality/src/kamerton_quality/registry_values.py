"""Literal quality-registry JSON, value, command and contained-path readers."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard, cast

from kamerton_build.strict_json import DuplicateJsonKeyError, StrictJsonError, load_unique_json
from kamerton_build.validation.rust_test_isolation import validate_rust_release_test_isolation


class RegistryError(ValueError):
    """A registry is incomplete, ambiguous, or unsafe."""


_WHOLE_COVERAGE_BASIS_POINTS = 10000  # 100 percent, with 100 basis points per percent.


def is_coverage_minimum(value: object) -> TypeGuard[int]:
    """Recognize a nonzero integer coverage floor; booleans are not measurements."""
    return type(value) is int and 1 <= value <= _WHOLE_COVERAGE_BASIS_POINTS


LiteralArgv = tuple[str, ...]
GateCommands = tuple[LiteralArgv, ...]

# These describe the existing measurements; they intentionally are not a shared metric.
COMPLEXITY_SEMANTICS = {
    "python": (
        "source_audit: 1 + if/for/async-for/while/except handlers, excluding nested declarations; "
        "BoolOp/Match are not counted. Ruff C901 also applies its native McCabe visitor "
        "at the same ceiling."
    ),
    "csharp": (
        "source_audit: 1 + lexical if/for/foreach/while/case/catch, &&/||, ternaries and "
        "non-default switch-expression arms in the function body."
    ),
    "rust": (
        "source_audit: 1 + lexical if/for/while/loop, => arms and &&/|| in the function's "
        "own body, excluding nested functions."
    ),
    "julia": (
        "Julia source parser: 1 + if/elseif/in/filter/while/catch/?/&&/|| syntax nodes, "
        "excluding nested functions, types and quotes; native C++ auxiliaries use the C++ profile."
    ),
    "mojo": (
        "source_audit: 1 + logical if/elif/for/while/except (including comptime), excluding "
        "nested declarations; boolean operators are not counted. Native C transport: "
        "1 + lexical if/for/while/case/&&/||/?."
    ),
    "cpp": (
        "clang-tidy readability-function-size BranchThreshold: control statements, not McCabe. "
        "source_audit_cpp counts code lines, excluding blank lines, comments and include/import "
        "lines, for file and class/struct/union limits and for production function bodies after "
        "their opening-brace line. No parameter ceiling."
    ),
}


@dataclass(frozen=True, slots=True)
class SourceBudgets:
    source_lines: int
    function_lines: int
    class_lines: int
    mccabe: int  # Complexity ceiling field; language-specific semantics are registered explicitly.


@dataclass(frozen=True, slots=True)
class SourceFinding:
    path: Path
    line_number: int
    rule_id: str
    message: str

    def render(self, repository_root: Path) -> str:
        relative = self.path.relative_to(repository_root)
        return (
            f"{relative}:{self.line_number}: {self.rule_id}: {self.message}. "
            + finding_guidance(self.rule_id)
        )


def finding_guidance(rule_id: str) -> str:
    if rule_id in {
        "SOURCE_MODULE_SIZE",
        "SOURCE_FUNCTION_SIZE",
        "SOURCE_CLASS_SIZE",
        "SOURCE_COMPLEXITY",
        "SOURCE_FOLDER_SIZE",
        "SOURCE_ORGANIZATION_EVASION",
    }:
        return (
            "Why: bounded responsibilities keep code understandable and reviewable. "
            "Fix: split by behavior or extract a cohesive helper; do not use numbered Part1/Part2, "
            "Misc, or alphabetical folders to hide the same responsibility. If the limit is "
            "counterproductive, record the reason and owner beside the code and request "
            "independent approval; the author cannot approve their own exception."
        )
    if rule_id.startswith("TEST_"):
        return (
            "Why: a test must state the behavior it checks and expose a real failure. "
            "Fix: describe the condition, arrange/act/assert sections and independent expected "
            "result; do not add tautologies, invented comparisons, skips or warning suppression. "
            "This integrity invariant is non-waivable; repair the test."
        )
    if rule_id.startswith("SHELL_"):
        return (
            "Why: build and test commands must remain explicit, reproducible and inspectable. "
            "Fix: use the declared native command or an ordinary typed helper; do not hide a "
            "command in eval, shell strings or an unregistered workflow action. This invariant "
            "is non-waivable; repair the command or review its actual registered scope."
        )
    return (
        "Why: readable, checked source makes mistakes visible during review and compilation. "
        "Fix the reported syntax, name or suppression at its source; do not bypass the check "
        "with a global switch-off, generated-file label or unmarked ignore. This invariant is "
        "non-waivable by a local suppression; a rule change needs the maintainer's decision."
    )


def _parse_budgets(value: object, label: str) -> SourceBudgets:
    if not isinstance(value, dict):
        raise RegistryError(f"{label} must be an object")
    budgets = cast(Mapping[str, object], value)
    require_exact_fields(
        budgets, frozenset({"source_lines", "function_lines", "class_lines", "mccabe"}), label
    )
    return SourceBudgets(
        *(
            _require_positive_integer(budgets[field], f"{label}.{field}")
            for field in ("source_lines", "function_lines", "class_lines", "mccabe")
        )
    )


def _print_gate_result(
    command: tuple[str, ...],
    component_id: str,
    gate_name: str,
    command_index: int,
    observation: Mapping[str, object],
) -> None:
    print(
        json.dumps(
            {
                "argv": list(command),
                "command_index": command_index,
                "component_id": component_id,
                "expected_exit": 0,
                "gate_id": gate_name,
                **observation,
            },
            separators=(",", ":"),
            sort_keys=True,
        )
    )


def duplication_result_origin(
    component_id: str, command_index: int, observed_exit: int
) -> Mapping[str, object]:
    return {
        "disposition": "shared_current_run_result",
        "observed_exit": observed_exit,
        "source_component_id": component_id,
        "source_command_index": command_index,
    }


def load_json_object(path: Path) -> Mapping[str, object]:
    try:
        document = load_unique_json(path)
    except DuplicateJsonKeyError as error:
        raise RegistryError(str(error)) from error
    except StrictJsonError as error:
        raise RegistryError(f"cannot read JSON object {path}: {error}") from error
    if not isinstance(document, dict) or not all(isinstance(key, str) for key in document):
        raise RegistryError(f"{path} must contain one JSON object")
    return cast(Mapping[str, object], document)


def require_exact_fields(
    document: Mapping[str, object], expected: frozenset[str], label: str
) -> None:
    actual = frozenset(document)
    if actual != expected:
        raise RegistryError(
            f"{label} fields differ; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def require_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or "\0" in value:
        raise RegistryError(f"{label} must be a nonempty NUL-free string")
    return value


def require_literal_argv(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise RegistryError(f"{label} must be a nonempty literal argv array")
    if not all(
        isinstance(argument, str) and argument and "\0" not in argument for argument in value
    ):
        raise RegistryError(f"{label} must contain only nonempty NUL-free strings")
    return tuple(cast(list[str], value))


def require_literal_commands(value: object, label: str) -> GateCommands:
    if not isinstance(value, list) or not value:
        raise RegistryError(f"{label} must be a nonempty array of literal argv arrays")
    return tuple(
        require_literal_argv(command, f"{label}[{command_index}]")
        for command_index, command in enumerate(value)
    )


def parse_pre_push_gates(
    component_id: str,
    required_gates: frozenset[str],
    label: str,
    component: Mapping[str, object],
    gates: Mapping[str, GateCommands],
) -> dict[str, GateCommands]:
    if "pre_push_gates" not in component:
        return {}
    raw_pre_push = component["pre_push_gates"]
    if not isinstance(raw_pre_push, dict) or not raw_pre_push:
        raise RegistryError(f"{label}.pre_push_gates must be a non-empty object")
    pre_push_gates: dict[str, GateCommands] = {}
    for gate_name, command in cast(Mapping[str, object], raw_pre_push).items():
        if gate_name not in required_gates:
            raise RegistryError(
                f"{component_id} pre_push_gates.{gate_name} is not an admitted gate"
            )
        parsed = require_literal_commands(command, f"{label}.pre_push_gates.{gate_name}")
        if set(parsed) & set(gates[gate_name]):
            raise RegistryError(
                f"{component_id} pre_push_gates.{gate_name} duplicates a train gate command"
            )
        pre_push_gates[gate_name] = parsed
    return pre_push_gates


REQUIRED_INTERPRETED_GATES = frozenset({"duplication", "format", "lint", "test", "typecheck"})
REQUIRED_COMPILED_GATES = frozenset({"build", "duplication", "format", "lint", "test", "typecheck"})
REQUIRED_GATES_BY_KIND = {
    "compiled": REQUIRED_COMPILED_GATES,
    "interpreted": REQUIRED_INTERPRETED_GATES,
}


def _require_gate_set(document: Mapping[str, object], field: str, expected: frozenset[str]) -> None:
    raw_required = document[field]
    if not isinstance(raw_required, list) or not all(
        isinstance(gate, str) for gate in raw_required
    ):
        raise RegistryError(f"{field} must be a string array")
    if frozenset(raw_required) != expected or len(raw_required) != len(expected):
        label = field.removeprefix("required_").replace("_", " ")
        raise RegistryError(f"required {label} are incomplete")


def _require_shared_minimums(value: object) -> None:
    if not isinstance(value, dict) or any(
        not isinstance(name, str) or not name or not is_coverage_minimum(minimum)
        for name, minimum in value.items()
    ):
        raise RegistryError(
            "Shared component minima must be measured integer basis points in 1..10,000. "
            "Each tool needs its own floor so unrelated coverage cannot hide a gap. "
            "Install actual current measurements; do not guess, use zero, lower a floor "
            "or merge unrelated tools. Missing measurement is a non-waivable prerequisite."
        )


def require_registry_gate_declarations(document: Mapping[str, object]) -> None:
    interpreted_fields = frozenset(
        {"required_interpreted_gates", "components", "complexity_semantics"}
    )
    compiled_fields = interpreted_fields | {"required_compiled_gates"}
    if frozenset(document) - {"shared_component_minimums"} not in {
        interpreted_fields,
        compiled_fields,
        compiled_fields | {"frontdoor"},
    }:
        require_exact_fields(document, compiled_fields, "quality registry")
    if "shared_component_minimums" in document:
        _require_shared_minimums(document["shared_component_minimums"])
    if "required_compiled_gates" in document:
        _require_gate_set(document, "required_compiled_gates", REQUIRED_COMPILED_GATES)
    _require_gate_set(document, "required_interpreted_gates", REQUIRED_INTERPRETED_GATES)
    if document["complexity_semantics"] != COMPLEXITY_SEMANTICS:
        raise RegistryError(
            "quality complexity semantics differ from the existing language checkers"
        )
    raw_components = document.get("components")
    if isinstance(raw_components, list) and all(isinstance(row, Mapping) for row in raw_components):
        validate_rust_release_test_isolation(raw_components, error_type=RegistryError)


def merge_pre_push_gates(
    gates: Mapping[str, GateCommands],
    pre_push_gates: Mapping[str, GateCommands],
) -> Mapping[str, GateCommands]:
    if not pre_push_gates:
        return gates
    return {
        gate_name: (*commands, *pre_push_gates.get(gate_name, ()))
        for gate_name, commands in gates.items()
    }


def contained_path(repository_root: Path, raw_path: str, label: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise RegistryError(f"{label} must be a contained relative path")
    resolved_root = repository_root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise RegistryError(f"{label} escapes repository root")
    return resolved


def _require_positive_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RegistryError(f"{label} must be a positive integer")
    return value


def add_repository(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repository-root", type=Path, default=Path())


def add_accounting_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    dependency_inventory: Callable[[argparse.Namespace], int],
) -> None:
    dependencies = commands.add_parser("inventory-dependencies")
    add_repository(dependencies)
    dependencies.add_argument("--check", action="store_true")
    dependencies.set_defaults(handler=dependency_inventory)


def add_registry_paths(parser: argparse.ArgumentParser) -> None:
    """Add the unchanged quality-registry path options consumed by the CLI."""

    parser.add_argument("--decision", type=Path, default=Path("spec/decisions/COV-001.json"))
    parser.add_argument("--quality-registry", type=Path, default=Path("spec/quality-gates.json"))
    parser.add_argument("--checker-registry", type=Path, default=Path("spec/checker-registry.json"))
    parser.add_argument("--engine-registry", type=Path, default=Path("spec/engines.json"))
    parser.add_argument("--source-ownership", type=Path, default=Path("spec/source-ownership.json"))
    parser.add_argument(
        "--configuration", type=Path, default=Path("spec/coverage/python.coveragerc")
    )
    parser.add_argument("--quality-lock", type=Path, default=Path("requirements/quality.lock.txt"))
