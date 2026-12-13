"""One language inventory derived from the current registered components and collectors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from ..coverage_evidence.coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope
from ..gate_registry import QualityComponent, RegistryError

# Order respects the existing native/bridge producers. These are component groupings,
# not another argv registry; every command remains owned by quality-gates/COV-001.
_ORDER = (
    "dotnet",
    "rust",
    "cpp",
    "julia",
    "python",
    "mojo",
    "shared_python_tooling",
    "docs_site",
)
_TOOLING = frozenset({"quality_tools", "smoke_harness", "benchmark_tui"})


def part_owners(
    identifier: str,
    components: Sequence[QualityComponent],
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> frozenset[str]:
    """One existing registered collector-owner census for version recording and replay."""
    prefixes = {
        "rust": ("rust_",),
        "cpp": ("cpp_", "hardware_limits_native"),
        "dotnet": ("dotnet_",),
        "python": ("python_", "canonical_reference"),
        "tooling": ("smoke_harness", "quality_tools", "build_tools", "benchmark_tui"),
    }
    if identifier == "julia":
        owners = frozenset(row.component_id for row in components if row.component_id == identifier)
    elif identifier in prefixes:
        owners = frozenset(
            row.component_id
            for row in components
            if row.component_id.startswith(prefixes[identifier])
        )
    else:
        raise CoverageArtifactError("coverage part input owner is unknown")
    return scope.filter_components(identifier, owners)


@dataclass(frozen=True, slots=True)
class Language:
    language_id: str
    components: tuple[QualityComponent, ...]

    @property
    def component_ids(self) -> frozenset[str]:
        return frozenset(row.component_id for row in self.components)

    @property
    def part_id(self) -> str | None:
        if self.language_id == "shared_python_tooling":
            return "tooling"
        return None if self.language_id in {"mojo", "docs_site"} else self.language_id


def language_for(component: QualityComponent) -> str:
    identifier = component.component_id
    if identifier in _TOOLING:
        return "shared_python_tooling"
    if identifier == "docs_site":
        return "docs_site"
    if identifier == "canonical_reference":
        return "python"
    if identifier == "hardware_limits_native":
        return "cpp"
    if identifier in {"julia", "mojo"}:
        return identifier
    for language in _ORDER:
        if language != "julia" and identifier.startswith(language + "_"):
            return language
    raise RegistryError(f"registered component has no language grouping: {identifier}")


def languages(components: Sequence[QualityComponent]) -> tuple[Language, ...]:
    grouped: dict[str, list[QualityComponent]] = {}
    for component in components:
        grouped.setdefault(language_for(component), []).append(component)
    result = tuple(Language(name, tuple(grouped[name])) for name in _ORDER if name in grouped)
    if sum(len(language.components) for language in result) != len(components):
        raise RegistryError("language grouping is not the complete component census")
    return result
