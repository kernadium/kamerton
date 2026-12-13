"""COV-001's approved duplicate test commands, and the argument differences each entry declares.

An approved ordinary test row runs once, under coverage, and reuses that run's result.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from ..registry_values import RegistryError, load_json_object

_DECLARED_DIFFERENCE_KEYS = frozenset({"ordinary_only_arguments", "covered_only_arguments"})


def _approved_rows(root: Path) -> list[dict[str, object]]:
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    execution = decision.get("execution")
    reuse = execution.get("test_reuse") if isinstance(execution, dict) else None
    rows = reuse.get("approved_duplicate_commands") if isinstance(reuse, dict) else None
    if not isinstance(rows, list) or not all(
        isinstance(row, dict)
        and isinstance(row.get("component_id"), str)
        and type(row.get("test_command_index")) is int
        and isinstance(row.get("coverage_command_id"), str)
        and _valid_declared_differences(row.get("declared_differences", {}))
        for row in rows
    ):
        raise RegistryError("COV-001 approved duplicate test commands are absent or malformed")
    return rows


def _valid_declared_differences(value: object) -> bool:
    """Only the two named lists of non-empty arguments, so nothing else can be waived."""
    return (
        isinstance(value, dict)
        and set(value) <= _DECLARED_DIFFERENCE_KEYS
        and all(
            isinstance(arguments, list)
            and arguments
            and all(isinstance(item, str) and item for item in arguments)
            for arguments in value.values()
        )
    )


def approved_duplicate_tests(root: Path) -> Mapping[tuple[str, int], str]:
    """COV-001's approved duplicate test commands: (component, test index) -> coverage command."""
    return {
        (cast(str, row["component_id"]), cast(int, row["test_command_index"])): cast(
            str, row["coverage_command_id"]
        )
        for row in _approved_rows(root)
    }


def declared_differences(
    root: Path, coverage_command_id: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The arguments only the ordinary row has, and those only the covered row has.

    COV-001 declares them per approved entry; an entry without a declaration must match exactly.
    """
    rows = [
        row for row in _approved_rows(root) if row["coverage_command_id"] == coverage_command_id
    ]
    if len(rows) != 1:
        raise RegistryError("coverage test reuse has no single approved entry")
    declared = cast(dict[str, list[str]], rows[0].get("declared_differences", {}))
    return (
        tuple(declared.get("ordinary_only_arguments", ())),
        tuple(declared.get("covered_only_arguments", ())),
    )


__all__ = ["approved_duplicate_tests", "declared_differences"]
