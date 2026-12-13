"""JAX runner-owned adapters for facade composition.

Cancellation remains deferred: the saved alias had no operation callers and its shared
owner is absent from the current contract baseline. No no-op replacement is provided.
"""

from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ReportContractError,
    ReportSerializationError,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestParseError,
    parse_request,
)

from .inspection.diagnostic_snapshot import (
    DiagnosticRuntimeEvidence,
    capture_diagnostic_inspection_request,
)
from .training.training_step import TrainingStepRequest, TrainingStepResult, compose_training_step

__all__ = [
    "DiagnosticRuntimeEvidence",
    "EngineReport",
    "ParsedRequest",
    "ReportContractError",
    "ReportSerializationError",
    "RequestParseError",
    "TrainingStepRequest",
    "TrainingStepResult",
    "capture_diagnostic_inspection_request",
    "compose_training_step",
    "parse_request",
    "serialize_report",
]
