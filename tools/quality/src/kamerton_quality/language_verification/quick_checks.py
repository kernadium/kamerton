"""Run the existing quick whole-repository checks once, outside language retention."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

from .. import fail_fast as _fail_fast
from .. import gate_registry
from ..architecture_edges import architecture_edges
from ..dependencies import dependency_inventory
from ..execution_resources import fresh_log_directory, run_forwarded
from ..gate_registry import QualityComponent
from ..manual_core import manual_core


def _observe(identifier: str, check: Callable[[], object]) -> Mapping[str, object]:
    try:
        value = check()
        passed = value is not False and (type(value) is not int or value == 0)
        return {
            "check_id": identifier,
            "status": "passed" if passed else "failed",
            "observed_exit": value if type(value) is int else None,
        }
    except Exception as error:
        return {
            "check_id": identifier,
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
        }


def run(
    root: Path,
    comparison: str,
    components: tuple[QualityComponent, ...],
    *,
    fail_fast: bool = False,
) -> tuple[Mapping[str, object], ...]:
    """The original global failures remain failures; no duplicate-code waiver is introduced."""
    only_duplication = tuple(
        replace(row, gates={"duplication": row.gates["duplication"]})
        for row in components
        if "duplication" in row.gates
    )
    checks = (
        ("format", lambda: run_forwarded(("make", "format-check"), cwd=root, env=os.environ)),
        (
            "source",
            lambda: gate_registry.run_source_tree_checks(
                root, manual_core.check_manual_core, comparison
            ),
        ),
        ("architecture", lambda: architecture_edges.run_gate(root)),
        ("dependency_inventory", lambda: dependency_inventory.verify_dependency_inventory(root)),
        ("dependency_document", lambda: dependency_inventory.check_dependency_document(root)),
        (
            "duplication",
            lambda: gate_registry.run_registered_gates(
                root,
                only_duplication,
                comparison_ref=comparison,
                recording=gate_registry.GateRecording(
                    fresh_log_directory(root, "gates"), fail_fast=fail_fast
                ),
            ),
        ),
    )
    observed: list[Mapping[str, object]] = []
    stopped = False
    for identifier, check in checks:
        if stopped:
            observed.append(
                {
                    "check_id": identifier,
                    "status": "unavailable",
                    "disposition": _fail_fast.STOPPED_FAIL_FAST,
                }
            )
            continue
        row = _observe(identifier, check)
        observed.append(row)
        if fail_fast and row.get("status") != "passed":
            stopped = True
    return tuple(observed)
