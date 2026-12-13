"""Architecture facade, dependency, and operator facts read from ARCH-001.json."""

from __future__ import annotations

from pathlib import Path

from .spec_views import load_json_object, require_int, require_object, require_string

_ARCH_PATH = "spec/decisions/ARCH-001.json"


def architecture_input_paths(root: Path) -> tuple[Path, ...]:
    """Return the architecture decision file consumed by architecture_facts."""
    return (root / _ARCH_PATH,)


def _require_non_empty_strings(raw: object, context: str) -> tuple[str, ...]:
    if (
        not isinstance(raw, list)
        or not raw
        or not all(isinstance(item, str) and item.strip() for item in raw)
    ):
        raise ValueError(f"{context} requires a non-empty string list")
    return tuple(raw)


def _facade_table(
    facade_order: tuple[str, ...],
    raw_facades: object,
    expected_facade_count: int,
    expected_operation_count: int,
) -> str:
    if not isinstance(raw_facades, list) or len(raw_facades) != expected_facade_count:
        raise ValueError(f"{_ARCH_PATH} facade count does not match counts.facade_count")
    by_id: dict[str, dict[str, object]] = {}
    for entry in raw_facades:
        if not isinstance(entry, dict):
            raise ValueError(f"{_ARCH_PATH} facade entry is not an object")
        facade_id = require_string(entry, "facade_id", _ARCH_PATH)
        if facade_id in by_id:
            raise ValueError(f"{_ARCH_PATH} repeats facade_id: {facade_id}")
        by_id[facade_id] = entry
    if set(facade_order) != set(by_id) or len(facade_order) != expected_facade_count:
        raise ValueError(f"{_ARCH_PATH} facade_order does not match facades")
    total_operations = 0
    lines = [
        "| Concern area | Operations | Allowed dependencies | Responsibility |",
        "|---|---:|---|---|",
    ]
    for facade_id in facade_order:
        facade = by_id[facade_id]
        operations = _require_non_empty_strings(
            facade.get("public_operations"), f"{_ARCH_PATH} {facade_id} public_operations"
        )
        dependencies = _require_non_empty_strings(
            facade.get("dependencies"), f"{_ARCH_PATH} {facade_id} dependencies"
        )
        responsibility = require_string(facade, "responsibility", f"{_ARCH_PATH} {facade_id}")
        total_operations += len(operations)
        dependency_text = ", ".join(f"`{dependency}`" for dependency in dependencies)
        lines.append(
            f"| `{facade_id}` | {len(operations)} | {dependency_text} | {responsibility} |"
        )
    if total_operations != expected_operation_count:
        raise ValueError(
            f"{_ARCH_PATH} total public_operations ({total_operations}) "
            f"does not match counts.facade_operation_count ({expected_operation_count})"
        )
    return "\n".join(lines)


def _operator_table(raw_operators: object, expected_operator_count: int) -> str:
    if not isinstance(raw_operators, list) or len(raw_operators) != expected_operator_count:
        raise ValueError(f"{_ARCH_PATH} operator count does not match counts.operator_count")
    lines = [
        "| Operator | Reduction | Cache participation |",
        "|---|---|---|",
    ]
    seen: set[str] = set()
    for entry in raw_operators:
        if not isinstance(entry, dict):
            raise ValueError(f"{_ARCH_PATH} operator entry is not an object")
        operator_id = require_string(entry, "operator_id", _ARCH_PATH)
        if operator_id in seen:
            raise ValueError(f"{_ARCH_PATH} repeats operator_id: {operator_id}")
        seen.add(operator_id)
        has_reduction = entry.get("has_reduction")
        if not isinstance(has_reduction, bool):
            raise ValueError(f"{_ARCH_PATH} {operator_id} lacks boolean has_reduction")
        cache_note = require_string(entry, "cache_participation", f"{_ARCH_PATH} {operator_id}")
        reduction_text = "yes" if has_reduction else "no"
        lines.append(f"| `{operator_id}` | {reduction_text} | {cache_note} |")
    return "\n".join(lines)


def architecture_facts(root: Path) -> dict[str, object]:
    """Derive ARCH-001 counts, concern-area table, and operator table fail-closed."""
    document = load_json_object(root / _ARCH_PATH)
    normative = require_object(document, "normative_value", _ARCH_PATH)
    counts = require_object(normative, "counts", _ARCH_PATH)
    facade_count = require_int(counts, "facade_count", _ARCH_PATH)
    operation_count = require_int(counts, "facade_operation_count", _ARCH_PATH)
    operator_count = require_int(counts, "operator_count", _ARCH_PATH)
    structure_count = require_int(counts, "structure_count", _ARCH_PATH)
    facade_order = _require_non_empty_strings(
        normative.get("facade_order"), f"{_ARCH_PATH} facade_order"
    )
    structures = normative.get("structures")
    if not isinstance(structures, list) or len(structures) != structure_count:
        raise ValueError(f"{_ARCH_PATH} structure count does not match counts.structure_count")
    return {
        "facade_count": facade_count,
        "operation_count": operation_count,
        "operator_count": operator_count,
        "structure_count": structure_count,
        "facade_table": _facade_table(
            facade_order, normative.get("facades"), facade_count, operation_count
        ),
        "operator_table": _operator_table(normative.get("operators"), operator_count),
    }
