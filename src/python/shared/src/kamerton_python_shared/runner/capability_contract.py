"""Bind an ordinary discovery request and its published evidence to the same route."""

from collections.abc import Callable

import rfc8785
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, RequestedExecution
from kamerton_python_shared.capability.answer import (
    require_canonical_evidence_document,
    require_matching_evidence_references,
)
from kamerton_python_shared.capability.payloads import require_matching_capability_payloads
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from kamerton_python_shared.runner.capability_projection import PublicCapabilityCapture


def require_capability_envelope(
    request: ParsedRequest, invalid: Callable[[str], Exception] = ValueError
) -> None:
    if (
        request.contract_id != PROTOCOL_CONTRACT
        or request.verb != "capabilities"
        or not request.request_id
        or not request.configuration_is_object
        or request.configuration_json != b"{}"
        or request.inputs
        or request.allow_substitution
    ):
        raise invalid("capabilities requires empty configuration/inputs and no substitution")


def verify_public_capture(execution: RequestedExecution, captured: PublicCapabilityCapture) -> None:
    document = require_canonical_evidence_document(
        captured.evidence, canonical_encode=rfc8785.dumps
    )
    observations = document.get("observations")
    target = observations.get("target_identity") if isinstance(observations, dict) else None
    require_matching_evidence_references(
        captured.capabilities,
        captured.evidence,
        canonical_encode=rfc8785.dumps,
        expected_device_key={
            "engine_id": execution.engine_id,
            "backend_id": execution.backend_id,
            "provider_id": execution.provider_id,
            "device_id": execution.device_id,
            "target_identity": target,
        },
    )
    require_matching_capability_payloads(captured.evidence, captured.payloads)
