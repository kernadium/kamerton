"""Publish a capability report, its retained evidence and only its checksum-named sidecars."""

import sys
from dataclasses import replace
from pathlib import Path

import torch
from kamerton_canonical.runner.protocol.protocol_records import OrdinaryArtifactTransaction
from kamerton_canonical.runner.protocol.record_identity import output_reference
from kamerton_canonical.runner.protocol.report_records import (
    CapabilityRefusal,
    EngineReport,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from kamerton_python_shared.runner.capability_contract import verify_public_capture

from ..artifacts import request_relative
from ..publication import make_report
from .capture import capture_capabilities
from .observations import TargetUnavailableError


def publish_capabilities(
    request: ParsedRequest,
    device: torch.device,
    directory: Path,
    transaction: OrdinaryArtifactTransaction,
) -> EngineReport:
    execution = request.requested_execution
    if len(request.expected_outputs) != 1:
        raise ValueError("capabilities requires exactly one evidence declaration")
    (output,) = request.expected_outputs
    if (output.name, output.contract_id, output.media_type) != (
        "capability_evidence",
        PROTOCOL_CONTRACT,
        "application/json",
    ):
        raise ValueError("capability evidence must use the declared JSON protocol artifact")
    relative = request_relative(output.path)
    destination = transaction.destination(output.path, directory)
    try:
        captured = capture_capabilities(device, execution, output.path, tuple(sys.orig_argv))
    except TargetUnavailableError as error:
        predicate = ".".join(
            (
                execution.engine_id,
                execution.backend_id,
                execution.provider_id,
                "target_identity_observed",
            )
        )
        report = replace(
            make_report(request, execution),
            status="capability_refused",
            exit_code=5,
            refusal=CapabilityRefusal(
                reason_code="target_identity_not_observed",
                explanation=str(error),
                capability_predicate_id=predicate,
                predicate_value=False,
            ),
        )
        transaction.publish({}, serialize_report(report))
        return report
    verify_public_capture(execution, captured)
    reference = output_reference(request, output.name, captured.evidence)
    report = replace(
        make_report(request, execution, (reference,)),
        capabilities=freeze_protocol_json_object(captured.capabilities),
    )
    artifacts = {
        transaction.destination(str(relative.parent / name), directory): payload
        for name, payload in captured.payloads.items()
    }
    artifacts[destination] = captured.evidence
    transaction.publish(artifacts, serialize_report(report))
    return report
