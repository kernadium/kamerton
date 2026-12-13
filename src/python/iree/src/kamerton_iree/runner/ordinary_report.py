"""Closed protocol report, error classification, and artifact destination helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from kamerton_canonical.runner.protocol.protocol_records import OrdinaryArtifactTransaction
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ProtocolError,
    ReportExitCode,
    ReportStatus,
    freeze_protocol_json_object,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_canonical.tensorpack import TensorPackFormatError

from ..configuration import ConfigurationError
from ..engine.errors import EngineError, EngineErrorCode
from ..optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from .ordinary_route import GraphAdmissionError, resolved_private_execution


class GraphSourceFormatError(ValueError):
    """Refuse corrupt or digest-mismatched protocol source artifacts."""


class GraphSourceNonFiniteError(ValueError):
    """Refuse nonfinite tensor payloads at the protocol boundary."""


class ProtocolRecordError(ValueError):
    """Typed protocol-record admission or format refusal carrying exact status and exit code."""

    def __init__(self, status: ReportStatus, exit_code: ReportExitCode, message: str) -> None:
        self.status = status
        self.exit_code = exit_code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class OrdinaryLifecycleEvidence:
    """Actual lifecycle outcomes carried in the protocol report provenance fields."""

    train_steps: tuple[dict[str, object], ...]
    update_evidence: dict[str, object] | None
    source_state_configuration_sha256: str | None


def _failure(error: Exception) -> tuple[ReportStatus, ReportExitCode]:
    if isinstance(error, ProtocolRecordError):
        return error.status, error.exit_code
    if isinstance(error, GraphSourceNonFiniteError) or (
        isinstance(error, EngineError) and error.code is EngineErrorCode.NONFINITE
    ):
        return "non_finite", 3
    if isinstance(error, (OSError, TensorPackFormatError, GraphSourceFormatError)) or (
        isinstance(error, OptimizerStateError)
        and error.code is OptimizerStateErrorCode.INVALID_ARTIFACT
    ):
        return "io_or_format_error", 4
    if isinstance(error, (GraphAdmissionError, ConfigurationError, OptimizerStateError)) or (
        isinstance(error, EngineError) and error.code is not EngineErrorCode.RUNTIME_FAILURE
    ):
        return "usage_or_configuration_error", 2
    return "failed", 1


def output_destinations(
    request: ParsedRequest,
    directory: Path,
    publication: OrdinaryArtifactTransaction,
) -> dict[str, Path]:
    """Pin create-once output artifact paths inside the admitted output directory."""
    destinations: dict[str, Path] = {}
    for declaration in request.expected_outputs:
        path = publication.destination(declaration.path, directory)
        if declaration.name in destinations:
            raise GraphAdmissionError(f"duplicate output role: {declaration.name}")
        destinations[declaration.name] = path
    return destinations


def captured_output_references(
    request: ParsedRequest,
    payloads: dict[str, bytes],
) -> tuple[RequestArtifactReference, ...]:
    """Project exact published byte counts and SHA-256 digests in declared output order."""
    declared = {item.name for item in request.expected_outputs}
    if set(payloads) != declared:
        raise RuntimeError(
            f"captured output roles {sorted(payloads)} differ from declared {sorted(declared)}"
        )
    return tuple(
        RequestArtifactReference(
            name=declaration.name,
            path=declaration.path,
            contract_id=declaration.contract_id,
            media_type=declaration.media_type,
            byte_count=str(len(payloads[declaration.name])),
            sha256=hashlib.sha256(payloads[declaration.name]).hexdigest(),
        )
        for declaration in request.expected_outputs
    )


def graph_report(
    request: ParsedRequest,
    outputs: tuple[RequestArtifactReference, ...],
    *,
    error: Exception | None = None,
    snapshots: tuple[dict[str, object], ...] = (),
    lifecycle_evidence: OrdinaryLifecycleEvidence | None = None,
) -> EngineReport:
    """Publish only actual outcomes; never invent provider, evidence, or registration."""
    status: ReportStatus = "success"
    exit_code: ReportExitCode = 0
    if error is not None:
        status, exit_code = _failure(error)
    return EngineReport(
        contract_id=request.contract_id,
        request_id=request.request_id,
        request_sha256=request.request_sha256,
        verb=request.verb,
        status=status,
        exit_code=exit_code,
        requested_execution=request.requested_execution,
        resolved_execution=resolved_private_execution(request),
        inputs=request.inputs,
        outputs=outputs,
        error=(
            None
            if error is None
            else ProtocolError(
                reason_code=status,
                message=str(error) or type(error).__name__,
                reached_route=None,
            )
        ),
        refusal=None,
        capabilities=None,
        provenance=freeze_protocol_json_object(
            {
                "snapshots": list(snapshots),
                "train_steps": []
                if lifecycle_evidence is None
                else list(lifecycle_evidence.train_steps),
                "selftest": None,
                "update_evidence": None
                if lifecycle_evidence is None
                else lifecycle_evidence.update_evidence,
                "source_state_configuration_sha256": None
                if lifecycle_evidence is None
                else lifecycle_evidence.source_state_configuration_sha256,
            }
        ),
    )
