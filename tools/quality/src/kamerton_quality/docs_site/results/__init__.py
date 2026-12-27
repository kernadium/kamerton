"""Public preview benchmark results pin reading, ceiling auditing, and input tracking."""

from __future__ import annotations

from .escalations import (
    CeilingAuditSummary,
    audit_ceiling_rows,
    require_passing_output_checks,
)
from .hardware_binding import (
    RESULTS_PROBE_EVIDENCE_SCHEMA,
    export_hardware_probe_evidence,
)
from .limitations import (
    NOT_YET_KNOWN,
    PYTORCH_LIMITATIONS_PARAGRAPH,
    REVIEWED_ROUTE_TIME_NOTES,
    V010_JAX_GPU_TRAINING_PROFILE_ID,
    V010_JAX_GPU_TUNING_NOTE,
    V010_PUBLIC_RESULTS_REVISION,
    V010_PYTORCH_AUTOCAST_NOTE,
    V010_PYTORCH_BF16_BATCH1_PROFILE_ID,
    V010_PYTORCH_LIMITATIONS_PARAGRAPH,
    V010_STORED_ROUTE_TIME_NOTES,
    WHERE_TIME_GOES_HEADING,
    CodeOwner,
    SlowEngineLimitation,
    format_slow_engine_limitations_markdown,
    slow_engine_notes_from_design_reasons,
    v010_stored_result_notes,
)
from .models import PreviewResults, ResultRow, ResultsPin, ResultsRequirement
from .reader import read_preview_results, results_input_paths
from .run_durations import (
    EngineElapsedDuration,
    RunDurationsSummary,
    format_elapsed_duration,
    format_run_durations_markdown,
    format_run_durations_method_html,
    summarize_console_run_durations,
    summarize_run_durations_from_summaries,
)

__all__ = [
    "NOT_YET_KNOWN",
    "PYTORCH_LIMITATIONS_PARAGRAPH",
    "RESULTS_PROBE_EVIDENCE_SCHEMA",
    "REVIEWED_ROUTE_TIME_NOTES",
    "V010_JAX_GPU_TRAINING_PROFILE_ID",
    "V010_JAX_GPU_TUNING_NOTE",
    "V010_PUBLIC_RESULTS_REVISION",
    "V010_PYTORCH_AUTOCAST_NOTE",
    "V010_PYTORCH_BF16_BATCH1_PROFILE_ID",
    "V010_PYTORCH_LIMITATIONS_PARAGRAPH",
    "V010_STORED_ROUTE_TIME_NOTES",
    "WHERE_TIME_GOES_HEADING",
    "CeilingAuditSummary",
    "CodeOwner",
    "EngineElapsedDuration",
    "PreviewResults",
    "ResultRow",
    "ResultsPin",
    "ResultsRequirement",
    "RunDurationsSummary",
    "SlowEngineLimitation",
    "audit_ceiling_rows",
    "export_hardware_probe_evidence",
    "format_elapsed_duration",
    "format_run_durations_markdown",
    "format_run_durations_method_html",
    "format_slow_engine_limitations_markdown",
    "read_preview_results",
    "require_passing_output_checks",
    "results_input_paths",
    "slow_engine_notes_from_design_reasons",
    "summarize_console_run_durations",
    "summarize_run_durations_from_summaries",
    "v010_stored_result_notes",
]
