"""Require sys.monitoring; only fresh collected results can prove coverage floors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ..coverage_core.coverage_gate import CoverageError
from ..coverage_core.coverage_guarantees import (
    PYTHON_CORE_POLICY_REVISION,
    verify_coverage_guarantees,
)
from ..gate_registry import load_json_object
from .coverage_python_runtime import input_fields as runtime_input_fields

SUITES = {
    "python_coverage_run": (
        "canonical-reference/src/kamerton_canonical",
        "canonical_reference",
    ),
    "python_harness_coverage_run": (
        "tools/test-harness/src/kamerton_benchmark",
        "benchmark_harness",
    ),
    "python_quality_coverage_run": ("tools/quality/src/kamerton_quality", "quality_tools"),
    "python_triton_coverage_run": ("src/python/triton/src/kamerton_triton", None),
    "python_jax_coverage_run": ("src/python/jax/src/kamerton_jax", None),
    "python_iree_coverage_run": ("src/python/iree/src/kamerton_iree", None),
}


def suite_spec(root: Path, command_id: str) -> str:
    """Bind collector scope; collection facts do not depend on later floor judgement."""
    if command_id not in SUITES:
        raise CoverageError("COV001_INVALID_INPUT", "Python suite source-floor binding is absent")
    prefix, component = SUITES[command_id]
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    verify_coverage_guarantees(decision)
    thresholds = decision.get("thresholds")
    if not isinstance(thresholds, dict):
        raise CoverageError("COV001_INVALID_INPUT", "Python suite floors are absent")
    if component in {"canonical_reference", "benchmark_harness"}:
        rows = thresholds.get("protected_source_subfloors")
        candidates = (
            [row for row in rows if isinstance(row, dict) and row.get("component_id") == component]
            if isinstance(rows, list)
            else []
        )
        if len(candidates) != 1 or candidates[0].get("source_root") != prefix:
            raise CoverageError(
                "COV001_INVALID_INPUT", "Python suite protected source floor differs"
            )
    return prefix


def enabled(root: Path) -> bool:
    path = root / "spec/decisions/COV-001.json"
    if not path.exists() and not path.is_symlink():
        return False
    decision = load_json_object(path)
    execution = decision.get("execution")
    if not isinstance(execution, dict) or "python_coverage_core" not in execution:
        revision = decision.get("revision")
        if type(revision) is int and revision >= PYTHON_CORE_POLICY_REVISION:
            raise CoverageError(
                "COV001_INVALID_INPUT", "required Python coverage core policy is absent"
            )
        return False
    policy = execution["python_coverage_core"]
    if (
        not isinstance(policy, dict)
        or policy.get("default_core") != "sys.monitoring"
        or policy.get("actual_core_required") is not True
    ):
        raise CoverageError("COV001_INVALID_INPUT", "Python coverage core policy differs")
    return True


def input_fields(
    root: Path,
    engine_ids: Sequence[str],
) -> Mapping[str, object]:
    """Record the actual current runtime, without historical reconstruction."""
    return runtime_input_fields(root, engine_ids)


def select_core(root: Path, command_id: str) -> Mapping[str, object]:
    """Every registered suite uses SysMonitor, independent of old margins."""
    prefix = suite_spec(root, command_id)
    return {
        "command_id": command_id,
        "expected_core": "SysMonitor",
        "source_root": prefix,
        "reason": "required_sysmonitor_fresh_floor",
    }


def validate_selection(root: Path, record: Mapping[str, object], command_id: str) -> None:
    """Re-derive all fields from authenticated raw/current source, not the record's own counts."""
    selected = select_core(root, command_id)
    if set(record) != set(selected) | {"actual_core", "status"} or any(
        record.get(name) != value for name, value in selected.items()
    ):
        raise CoverageError("COV001_PYTHON_CORE", "Python core authenticated selection differs")
