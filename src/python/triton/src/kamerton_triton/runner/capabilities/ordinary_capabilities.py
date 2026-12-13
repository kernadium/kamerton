"""PROTOCOL-001 ``capabilities`` verb for the python_triton python_triton route.

Admission follows ``capabilities_verb_evidence.request_rules``. The route device is selected and
its runtime target identity observed before anything is advertised: an absent observation is the
registered target-identity capability refusal (exit 5), never a guessed identity, a CPU fallback
or a row inferred from a name. On an executable device the engine's authenticated snapshot is
projected, its evidence artifact is committed create-once, and the success report carries the
PROTOCOL-001 five-field result, including the authenticated build-owned fixture roster
digest and source-owned training residency rows.
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import rfc8785
from kamerton_canonical.runner.protocol.report_records import (
    CapabilityRefusal,
    EngineReport,
    ReportExitCode,
    ReportStatus,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    parse_request,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT
from kamerton_python_shared.runner.report_projection import (
    fp16_recipe_refusal_report,
    recipe_declares_fp16,
)

from kamerton_triton._internal import capability_runtime
from kamerton_triton.engine.capability.capability_identity import (
    CAPABILITY_BACKEND_ID,
    CAPABILITY_DEVICE_ID,
    CAPABILITY_ENGINE_ID,
    CAPABILITY_PROVIDER_ID,
    CAPABILITY_TARGET_ID,
)
from kamerton_triton.engine.capability.capability_query import query_capabilities

from .._ordinary_admission import resolved_execution
from .._ordinary_errors import ForwardRequestError, invalid
from .._ordinary_execution import _classify, _report
from .._ordinary_publication import ForwardPublication
from .._producer_identity import producer_facts
from .._registered_routes import require_registered_identifiers
from ._capability_projection import (
    TARGET_IDENTITY_NOT_OBSERVED,
    TARGET_IDENTITY_PREDICATE_ID,
    EvidencePublication,
    capabilities_document,
    verify_resident_forward_advertisement,
)
from ._resident_forward_sequence import resident_forward_sequence_rows

CAPABILITIES_VERB: Final = "capabilities"
_EVIDENCE_OUTPUT: Final = "capability_evidence"
_EVIDENCE_MEDIA_TYPE: Final = "application/json"
# Section 2.1b executable naming, in the registered engines' canonical relative argv form.
_ENGINE_EXECUTABLE: Final = f"kamerton-engine-{CAPABILITY_ENGINE_ID}"
_ROUTE_IDENTITY: Final = (
    CAPABILITY_ENGINE_ID,
    CAPABILITY_BACKEND_ID,
    CAPABILITY_PROVIDER_ID,
    CAPABILITY_TARGET_ID,
    CAPABILITY_DEVICE_ID,
)
_REFUSAL_EXPLANATION: Final = (
    "the hip_gpu0 route device is unavailable or did not expose its torch_gcn_arch_name "
    "target identity, so no capability of this route can be observed or advertised"
)
_EMPTY_PROVENANCE: Final[dict[str, object]] = {
    "snapshots": [],
    "train_steps": [],
    "selftest": None,
    "update_evidence": None,
    "source_state_configuration_sha256": None,
}


def execute_capabilities(
    payload: bytes, request_directory: Path, report_path: Path, *, request_file_name: str
) -> EngineReport:
    """Commit the capabilities answer report-last; the evidence artifact only on success.

    Malformed envelopes and unusable report destinations raise before a valid report can exist.
    """

    if not request_file_name or "/" in request_file_name or request_file_name in (".", ".."):
        raise ValueError("request_file_name must be the plain request file name")
    request = parse_request(payload)
    directory = request_directory.absolute()
    publication = ForwardPublication(request.output_directory, directory, report_path)
    if recipe_declares_fp16(request):
        report = fp16_recipe_refusal_report(_report(request, (), None))
        publication.publish({}, serialize_report(report))
        return report
    try:
        report, artifacts = _answer(request, directory, publication, request_file_name, report_path)
        publication.publish(artifacts, serialize_report(report))
    # PROTOCOL-001 operation_failure.report_first_exit_rule: once the report destination is
    # pinned, every Exception becomes a classified report; only BaseException escapes.
    except Exception as error:
        report = _report(request, (), _classify(error))
        publication.publish({}, serialize_report(report))
    return report


def _answer(
    request: ParsedRequest,
    directory: Path,
    publication: ForwardPublication,
    request_file_name: str,
    report_path: Path,
) -> tuple[EngineReport, dict[Path, bytes]]:
    try:
        destination = _admit(request, directory, publication)
    except ValueError as error:
        return _report(request, (), _classify(error)), {}
    try:
        anchor = capability_runtime.select_route_device_anchor()
        capability_runtime.observe_capability_runtime_device(anchor)
    except capability_runtime.CapabilityDeviceUnavailableError:
        # Only explicit absence is a target-identity refusal. Allocation/driver/probe
        # failures reach the existing report-first exception boundary.
        return _outcome_report(request, _TARGET_IDENTITY_REFUSAL), {}
    except Exception as error:
        failure = ForwardRequestError(
            "failed",
            1,
            str(error) or type(error).__name__,
            reason_code="allocation_failed"
            if capability_runtime.is_allocation_failure(error)
            else "device_probe_failed",
        )
        return _report(request, (), failure), {}
    try:
        producer_identity = hashlib.sha256(
            rfc8785.dumps(cast(Any, producer_facts().producer))
        ).hexdigest()
        observed_resident = resident_forward_sequence_rows(anchor)
        snapshot = query_capabilities(
            anchor,
            producer_identity,
            probe_operations=capability_runtime.TorchCapabilityProbeOperations(),
            resident_forward_sequence=observed_resident,
        )
        artifact = snapshot.evidence_artifact.canonical_bytes
        declaration = request.expected_outputs[0]
        reference = RequestArtifactReference(
            name=declaration.name,
            contract_id=declaration.contract_id,
            media_type=declaration.media_type,
            path=declaration.path,
            byte_count=str(len(artifact)),
            sha256=hashlib.sha256(artifact).hexdigest(),
        )
        report_relative = Path(os.path.relpath(report_path.absolute(), directory)).as_posix()
        argv = (_ENGINE_EXECUTABLE, CAPABILITIES_VERB, "--request", request_file_name)
        document = capabilities_document(
            snapshot,
            EvidencePublication(reference, (*argv, "--report", report_relative), producer_identity),
        )
        document["resident_forward_sequence"] = observed_resident
        verify_resident_forward_advertisement(document, artifact)
    except (RuntimeError, OSError, ValueError) as error:
        return _report(request, (), _classify(error)), {}
    success = _Outcome("success", 0, outputs=(reference,), capabilities=document)
    return _outcome_report(request, success), {destination: artifact}


def _admit(request: ParsedRequest, directory: Path, publication: ForwardPublication) -> Path:
    """Apply PROTOCOL-001 capabilities request rules before any device work."""

    if request.contract_id != PROTOCOL_CONTRACT or request.verb != CAPABILITIES_VERB:
        raise invalid("only the current capabilities request is accepted")
    if not request.request_id:
        raise invalid("capabilities requires a request identity")
    if not request.configuration_is_object or request.configuration_json != b"{}":
        raise invalid("capabilities configuration must be the empty object")
    if request.inputs or request.allow_substitution:
        raise invalid("capabilities admits no inputs and no substitution")
    declarations = request.expected_outputs
    if len(declarations) != 1 or (
        declarations[0].name,
        declarations[0].contract_id,
        declarations[0].media_type,
    ) != (_EVIDENCE_OUTPUT, PROTOCOL_CONTRACT, _EVIDENCE_MEDIA_TYPE):
        raise invalid("capabilities declares exactly one capability_evidence output")
    requested = request.requested_execution
    if (
        requested.engine_id,
        requested.backend_id,
        requested.provider_id,
        requested.target_id,
        requested.device_id,
    ) != _ROUTE_IDENTITY:
        raise invalid("capabilities requested a route this engine does not register")
    require_registered_identifiers(requested)
    return publication.destination(declarations[0].path, directory)


@dataclass(frozen=True, slots=True)
class _Outcome:
    """The report fields that distinguish one capabilities answer from another."""

    status: ReportStatus
    exit_code: ReportExitCode
    outputs: tuple[RequestArtifactReference, ...] = ()
    refusal: CapabilityRefusal | None = None
    capabilities: dict[str, object] | None = None


# PROTOCOL-001 target_identity.refusal: an absent observation is capability refusal under the
# registered target-identity predicate, which therefore evaluated false.
_TARGET_IDENTITY_REFUSAL: Final = _Outcome(
    "capability_refused",
    5,
    refusal=CapabilityRefusal(
        reason_code=TARGET_IDENTITY_NOT_OBSERVED,
        explanation=_REFUSAL_EXPLANATION,
        capability_predicate_id=TARGET_IDENTITY_PREDICATE_ID,
        predicate_value=False,
    ),
)


def _outcome_report(request: ParsedRequest, outcome: _Outcome) -> EngineReport:
    capabilities = outcome.capabilities
    return EngineReport(
        contract_id=PROTOCOL_CONTRACT,
        request_id=request.request_id,
        request_sha256=request.request_sha256,
        verb=request.verb,
        status=outcome.status,
        exit_code=outcome.exit_code,
        requested_execution=request.requested_execution,
        resolved_execution=resolved_execution(request),
        inputs=request.inputs,
        outputs=outcome.outputs,
        refusal=outcome.refusal,
        error=None,
        capabilities=None if capabilities is None else freeze_protocol_json_object(capabilities),
        provenance=freeze_protocol_json_object(_EMPTY_PROVENANCE),
    )


__all__ = ["CAPABILITIES_VERB", "execute_capabilities"]
