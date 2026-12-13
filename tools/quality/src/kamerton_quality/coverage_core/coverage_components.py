"""Coverage components follow native packages and existing designated shared units.

Engine ownership is resolved separately by the architecture/ownership check. A broad
quality-command path is not a source owner: several engines share the Rust/.NET root.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from kamerton_build.strict_json import load_unique_json

from ..coverage_julia import coverage_julia_groups
from ..package_layouts.python_comparison_anchors import COMPARISON_ANCHOR_OWNER_PREFIX
from ..registry_values import is_coverage_minimum
from .coverage_floor_report import ENGINE_MINIMUM_BASIS_POINTS, floor_line, state
from .coverage_source import CoverageCounts, CoverageSourceError

_TOOL_ROOTS = {
    "canonical-reference/src/kamerton_canonical": "canonical_reference",
    "tools/quality/src/kamerton_quality": "quality_tools",
    "tools/quality/src/kamerton_build": "build_tools",
    "tools/test-harness/src/kamerton_benchmark": "benchmark_harness",
    "tools/test-harness/src/kamerton_smoke": "smoke_harness",
    "tools/test-harness/probes/hardware_limits": "hardware_limits_native",
    "src/python/shared/src/kamerton_python_shared": "python_shared",
    "src/rust/test_support": "rust_test_support",
    "src/mojo/kamerton_mojo/cryptography": "mojo_cryptography",
}
# Derived: one percent is one hundred basis points; all comparisons use integer counts.
_BASIS_POINTS = 10000
_COUNT_NAMES = ("covered_statements", "total_statements", "covered_branches", "total_branches")


def _under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


def _manifest_component(root: Path, source: Path, family: str) -> str:
    """Find the sole nearest native package, never a workspace or test environment."""
    boundary = root / "src" / family
    current = source.parent
    while current != boundary:
        if family == "dotnet":
            manifests = tuple(current.glob("*.csproj"))
            if len(manifests) > 1:
                raise CoverageSourceError(f"ambiguous .NET package for {source}")
            if manifests:
                return "dotnet_shared:" + manifests[0].stem
        else:
            filename = "Cargo.toml" if family == "rust" else "Project.toml"
            manifest = current / filename
            if manifest.is_file() and not manifest.is_symlink():
                document = tomllib.loads(manifest.read_text(encoding="utf-8"))
                package = document.get("package", {}) if family == "rust" else document
                name = package.get("name") if isinstance(package, dict) else None
                if isinstance(name, str) and name:
                    return family + "_shared:" + name
        current = current.parent
    raise CoverageSourceError(f"no native {family} package owns {source.relative_to(root)}")


def _non_shared_component(relative: str, owner: str) -> str | None:
    if owner == "engine:julia":
        return coverage_julia_groups.engine_source_group(relative)
    if owner.startswith("engine:"):
        return owner.removeprefix("engine:")
    if owner.startswith(COMPARISON_ANCHOR_OWNER_PREFIX):
        if not owner.removeprefix(COMPARISON_ANCHOR_OWNER_PREFIX):
            raise CoverageSourceError(f"unrecognized source owner for {relative}: {owner}")
        return owner
    if owner != "shared":
        raise CoverageSourceError(f"unrecognized source owner for {relative}: {owner}")
    return None


def component_for_source(root: Path, relative: str, owner: str) -> str:
    """Resolve one component; an unknown shared source fails instead of escaping a floor."""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != relative:
        raise CoverageSourceError(f"non-canonical component source path: {relative}")
    direct = _non_shared_component(relative, owner)
    if direct is not None:
        return direct
    matches = [component for prefix, component in _TOOL_ROOTS.items() if _under(relative, prefix)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise CoverageSourceError(f"ambiguous shared-tool component for {relative}")
    for family in ("dotnet", "rust", "julia"):
        if _under(relative, "src/" + family):
            return _manifest_component(root, root / relative, family)
    if _under(relative, "src/cpp"):
        return _cpp_component(root, relative)
    raise CoverageSourceError(
        f"no unique coverage component for {relative}. Every production source needs a floor "
        "so untested shared code cannot escape coverage. Use its native package or existing "
        "designated shared unit; do not invent an exclusion or merge unrelated tools. "
        "This completeness invariant is non-waivable."
    )


def _cpp_component(root: Path, relative: str) -> str:
    layout = load_unique_json(root / "spec/cpp-package-layout.json")
    packages = layout.get("shared_packages") if isinstance(layout, dict) else None
    if not isinstance(packages, list):
        raise CoverageSourceError("C++ shared package designations are absent")
    roots = [
        row["path"]
        for row in packages
        if isinstance(row, dict)
        and isinstance(row.get("path"), str)
        and _under(relative, row["path"])
    ]
    if len(roots) != 1 or not (root / roots[0] / "CMakeLists.txt").is_file():
        raise CoverageSourceError(f"no unique native CMake package owns {relative}")
    return "cpp_shared:" + Path(roots[0]).name


def _counts(value: object) -> CoverageCounts:
    if not isinstance(value, dict) or any(
        type(value.get(name)) is not int or value[name] < 0 for name in _COUNT_NAMES
    ):
        raise CoverageSourceError("component statement/branch counts are absent or invalid")
    return CoverageCounts(*(cast(int, value[name]) for name in _COUNT_NAMES))


def component_counts(
    root: Path, files: Sequence[Mapping[str, object]]
) -> Mapping[str, CoverageCounts]:
    """Count the existing per-file statement/branch projection exactly once per source."""
    result: dict[str, CoverageCounts] = {}
    seen: set[str] = set()
    for row in files:
        relative, owner = row.get("path"), row.get("owner")
        if not isinstance(relative, str) or not isinstance(owner, str) or relative in seen:
            raise CoverageSourceError("coverage component source is missing or counted twice")
        seen.add(relative)
        component = component_for_source(root, relative, owner)
        current = _counts(row.get("counts"))
        result[component] = result.get(component, CoverageCounts(0, 0, 0, 0)) + current
    if not result:
        raise CoverageSourceError("coverage component denominator is empty")
    return result


def _minimums(
    root: Path, decision: Mapping[str, object], rows: Sequence[object]
) -> Mapping[str, int]:
    thresholds = decision.get("thresholds")
    if not isinstance(thresholds, dict):
        raise CoverageSourceError("component coverage minimums are absent")
    registry = load_unique_json(root / "spec/quality-gates.json")
    shared = registry.get("shared_component_minimums") if isinstance(registry, dict) else None
    if not isinstance(shared, dict):
        raise CoverageSourceError("measured shared component minimums are absent")
    minimums: dict[str, int] = {}
    for name, minimum in shared.items():
        if not isinstance(name, str) or not name or not is_coverage_minimum(minimum):
            raise CoverageSourceError("shared component minimum must be fixed nonzero basis points")
        minimums[name] = minimum
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("engine_id"), str):
            raise CoverageSourceError("engine coverage component is malformed")
        minimums[row["engine_id"]] = ENGINE_MINIMUM_BASIS_POINTS
    minimums.update(_protected_minimums(thresholds))
    return minimums


def _protected_minimums(thresholds: Mapping[str, object]) -> Mapping[str, int]:
    protected = thresholds.get("protected_source_subfloors")
    if not isinstance(protected, list):
        raise CoverageSourceError("protected component minimums are absent")
    minimums: dict[str, int] = {}
    for row in protected:
        if not isinstance(row, dict) or not isinstance(row.get("component_id"), str):
            raise CoverageSourceError("protected component minimum is malformed")
        minimum = row.get("minimum_basis_points")
        if not is_coverage_minimum(minimum):
            raise CoverageSourceError("protected component minimum is invalid")
        minimums[row["component_id"]] = minimum
    return minimums


def _canonical_counts(result: Mapping[str, object]) -> CoverageCounts:
    # The protected canonical floor uses ONLY its own invocation. Shared-tool and
    # engine counts use the merged executions, as their existing policies allow.
    protected = result.get("protected_source_subfloors")
    if not isinstance(protected, list):
        raise CoverageSourceError("canonical coverage report is absent")
    matches = [
        row
        for row in protected
        if isinstance(row, dict) and row.get("component_id") == "canonical_reference"
    ]
    if len(matches) != 1:
        raise CoverageSourceError("canonical coverage requires exactly its own invocation report")
    return _counts(matches[0].get("counts"))


def _deferred_floor_line(component: str, counts: CoverageCounts, minimum: int) -> str:
    head = (
        f"coverage floor component {component}: "
        f"covered_units={counts.covered_units} total_units={counts.total_units}"
    )
    if counts.total_units == 0:
        return f"{head} basis_points=undefined minimum={minimum} failed (empty)"
    basis_points = _BASIS_POINTS * counts.covered_units // counts.total_units
    return f"{head} basis_points={basis_points} minimum={minimum} deferred_partial_rust"


def _component_report_row(
    component: str,
    counts: CoverageCounts,
    minimum: int,
    *,
    deferred: bool,
) -> dict[str, object]:
    if deferred:
        status = "deferred_partial_rust" if counts.total_units > 0 else "failed"
        state((_deferred_floor_line(component, counts, minimum),))
    else:
        passed = (
            counts.total_units > 0
            and _BASIS_POINTS * counts.covered_units >= minimum * counts.total_units
        )
        status = "passed" if passed else "failed"
        state((floor_line("component " + component, counts, minimum),))
    return {
        "component_id": component,
        "covered_units": counts.covered_units,
        "total_units": counts.total_units,
        "minimum_basis_points": minimum,
        "status": status,
    }


def verify_component_floors(
    root: Path,
    decision: Mapping[str, object],
    result: dict[str, object],
    *,
    deferred_components: frozenset[str] = frozenset(),
) -> None:
    """Judge each current component independently; absent measurements never pass."""
    rows, files = result.get("engines"), result.get("files")
    if not isinstance(rows, list) or not isinstance(files, list):
        raise CoverageSourceError("component coverage reports are absent")
    minimums = _minimums(root, decision, rows)
    engine_ids = {
        row["engine_id"]
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("engine_id"), str)
    }
    julia_components = coverage_julia_groups.REQUIRED_COMPONENTS if "julia" in engine_ids else ()
    if deferred_components & engine_ids.union(julia_components):
        raise CoverageSourceError("enforced engine floor cannot be deferred")
    totals = dict(component_counts(root, files))
    for component in julia_components:
        totals.setdefault(component, CoverageCounts(0, 0, 0, 0))
    if "canonical_reference" in totals:
        totals["canonical_reference"] = _canonical_counts(result)
    reports: list[dict[str, object]] = []
    for component, counts in sorted(totals.items()):
        floor_owner = "julia" if component in coverage_julia_groups.ENGINE_GROUPS else component
        minimum = minimums.get(floor_owner)
        if minimum is None:
            raise CoverageSourceError(
                f"no measured minimum exists for component {component}. "
                "Why: each tool needs its own floor so unrelated coverage cannot hide a gap. "
                "Fix: obtain actual current coverage in the next required full run and set "
                "its measured minimum in spec/quality-gates.json shared_component_minimums. "
                "Do not guess, lower a floor, exclude the source or merge unrelated tools. "
                "This acceptance prerequisite is non-waivable; pending measurement is not PASS."
            )
        reports.append(
            _component_report_row(
                component, counts, minimum, deferred=component in deferred_components
            )
        )
    result["components"] = reports
    allowed_statuses = {"passed", "deferred_partial_rust"} if deferred_components else {"passed"}
    if any(row["status"] not in allowed_statuses for row in reports):
        result["status"] = "failed"
