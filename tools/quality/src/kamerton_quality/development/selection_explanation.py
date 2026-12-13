"""Classify changed paths and render one-line selection explanations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from kamerton_smoke.input_ownership import (
    InputComponent,
    docs_site_consumers,
    input_consumers,
)
from kamerton_smoke.shared_code_map import cross_family_source_consumers, shared_code_rule

FALLBACK_ALL_FAMILIES = "fallback:all-families"
_PREFIX_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("tools/benchmark-tui/", "shared:benchmark_tui"),
    ("tools/test-harness/probes/hardware_limits/rocm/", "shared:cpp"),
    ("src/mojo/tests/max_gpu/compiled/", "shared:mojo"),
    ("tools/quality/tests/", "shared:quality-tests"),
    ("spec/coverage/", "shared:verification-rules"),
    ("tools/quality/src/", "shared:verification"),
)
_EXACT_CATEGORIES: dict[str, str] = {
    "tools/quality/tests/source_organization/test_mojo_source_inputs.py": "shared:mojo",
    "tools/test-harness/tests/benchmark_registered_runtime_support.py": "shared:quality-tests",
    "spec/checker-registry.json": "shared:verification-rules",
    ".coveragerc": "shared:verification-rules",
    "spec/decisions/COV-001.json": "shared:verification-rules",
}


def _scoped_category(path: str) -> str:
    rule = shared_code_rule(path)
    if rule is not None:
        return rule.category
    exact = _EXACT_CATEGORIES.get(path)
    if exact is not None:
        return exact
    for prefix, category in _PREFIX_CATEGORIES:
        if path.startswith(prefix):
            return category
    if path.startswith("src/"):
        family = path.removeprefix("src/").partition("/")[0]
        if family:
            if cross_family_source_consumers(path):
                return f"cross-family:{family}"
            return f"family:{family}"
    return FALLBACK_ALL_FAMILIES


def classify_path(
    path: str, components: Sequence[InputComponent], *, instrumented: bool = False
) -> str:
    """Return the coarse trigger category explaining why path selected its consumers."""
    all_components = frozenset(component.component_id for component in components)
    docs_owners = docs_site_consumers(path, instrumented=instrumented)
    if docs_owners is not None and "docs_site" in all_components:
        return "docs_site"
    if input_consumers(path, components, instrumented=instrumented) == all_components:
        return FALLBACK_ALL_FAMILIES
    return _scoped_category(path)


def explain_paths(
    paths: Iterable[str], components: Sequence[InputComponent], *, instrumented: bool = False
) -> tuple[str, ...]:
    """Return sorted unique trigger categories for the supplied changed paths."""
    return tuple(
        sorted({classify_path(path, components, instrumented=instrumented) for path in paths})
    )


def format_selection_reason(
    run_targets: Iterable[str], kept_targets: Iterable[str], triggers: Iterable[str]
) -> str:
    """Render one single-line explanation of selected targets, kept targets, and triggers."""
    run_text = ",".join(sorted(set(run_targets))) or "none"
    kept_text = ",".join(sorted(set(kept_targets))) or "none"
    trigger_text = ",".join(sorted(set(triggers))) or "unchanged"
    return f"selection_reason: run={run_text} kept={kept_text} triggers={trigger_text}"
