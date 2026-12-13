"""Development coverage scope value shared across collection, replay, and judgment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CoverageScope:
    """Development coverage scope; full coverage keeps rust_engines=None."""

    rust_engines: frozenset[str] | None = None

    def rust_engines_for(self, unit: str | None) -> frozenset[str] | None:
        return self.rust_engines if unit == "rust" else None

    def filter_components(self, unit: str, component_ids: frozenset[str]) -> frozenset[str]:
        selected = self.rust_engines_for(unit)
        return component_ids if selected is None else component_ids & selected


FULL_COVERAGE_SCOPE = CoverageScope()
