"""The timed commands accept explicitly named comparison anchors alongside the ranked roster."""

from collections.abc import Sequence
from pathlib import Path

from ..forward_session.settings import load_session_settings
from ..jsonio import BenchmarkError
from ..learning.route_discovery import (
    LearningRouteDescriptor,
    discover_registered_routes,
    matching_routes,
)
from ..preview.comparison_anchors import COMPARISON_ANCHORS_PATH, comparison_anchor_routes

_ANCHOR_SETTINGS = Path("benchmarks/plans/comparison-anchors")


def discover_timing_routes(
    root: Path, selectors: Sequence[str]
) -> tuple[LearningRouteDescriptor, ...]:
    """An ordinary run with no selector remains exactly the ranked roster."""
    ranked = discover_registered_routes(root)
    if all(matching_routes(ranked, name) for name in selectors):
        return ranked
    if not (root / COMPARISON_ANCHORS_PATH).is_file():
        return ranked
    comparisons = []
    for route in comparison_anchor_routes(root):
        if route.engine_id != "python_pytorch" or route.execution_mode != "eager":
            continue
        if not {
            route.plan_id,
            route.engine_id,
            f"{route.engine_id}:{route.backend_id}",
        }.intersection(selectors):
            continue
        # Derive the filename from the validated target, never from a caller-supplied path.
        configuration = f"pytorch_{route.target_id}_bf16"
        path = _ANCHOR_SETTINGS / f"{configuration}.json"
        settings = load_session_settings(root, path)
        if settings.plan_id != configuration or route.plan_id != configuration:
            raise BenchmarkError("BENCH_SESSION_ROUTE", "comparison plan and configuration differ")
        comparisons.append(
            LearningRouteDescriptor.from_template(
                path, settings.document, display_name=route.name, device=route.device
            )
        )
    return (*ranked, *comparisons)
