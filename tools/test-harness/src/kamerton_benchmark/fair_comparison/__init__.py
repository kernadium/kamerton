"""Fair-comparison benchmark disclosure contracts, extractors, and Markdown renderer."""

from __future__ import annotations

from .design_reasons import (
    DESIGN_REASONS_PATH,
    DESIGN_REASONS_SCHEMA,
    OWNERSHIP_RULE,
    design_reason_from_mapping,
    load_engine_design_reasons,
)
from .external_memory import (
    EXTERNAL_MEASUREMENT_ORIGIN,
    extract_external_memory,
)
from .extractors import (
    extract_compute_threads,
    extract_fair_comparison_context,
    extract_framework_versions,
)
from .markdown import render_training_fair_comparison_markdown
from .timing_extractor import extract_training_step_times

__all__ = [
    "DESIGN_REASONS_PATH",
    "DESIGN_REASONS_SCHEMA",
    "EXTERNAL_MEASUREMENT_ORIGIN",
    "OWNERSHIP_RULE",
    "design_reason_from_mapping",
    "extract_compute_threads",
    "extract_external_memory",
    "extract_fair_comparison_context",
    "extract_framework_versions",
    "extract_training_step_times",
    "load_engine_design_reasons",
    "render_training_fair_comparison_markdown",
]
