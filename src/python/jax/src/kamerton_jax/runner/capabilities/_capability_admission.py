"""Admitted own capability publication under the successor contract."""

import hashlib
import os
import sys
from contextlib import suppress
from dataclasses import replace
from pathlib import Path, PurePosixPath

import numpy as np
from kamerton_canonical.runner.protocol.report_records import (
    CapabilityRefusal,
    EngineReport,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    parse_request,
)
from kamerton_python_shared.capability.payloads import PAYLOAD_SUBDIRECTORY
from kamerton_python_shared.route_selection import route_identity
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT
from kamerton_python_shared.runner.capability_contract import (
    require_capability_envelope,
    verify_public_capture,
)
from kamerton_python_shared.runner.report_projection import (
    fp16_recipe_refusal_report,
    recipe_declares_fp16,
)

from ..._internal import jax_backend, ordinary_runtime
from ..._internal.execution_device import ROCM_DEVICE
from ...data_type import TensorView
from ...engine.capability.capability_observation import CapabilityTargetNotObservedError
from .._ordinary_admission import (
    admit_outputs,
    resolved_execution,
    select_route_device,
)
from .._ordinary_errors import invalid
from .._ordinary_publication import OrdinaryPublication
from .._ordinary_report import classify_failure, ordinary_report
from .public_capabilities import capture_public_capabilities


def admit_capabilities(
    request: ParsedRequest, directory: Path, publication: OrdinaryPublication
) -> Path:
    """Pin the exact one-artifact declaration before device selection or build-resource reads."""
    require_capability_envelope(request, invalid)
    if request.requested_execution != resolved_execution(request):
        raise invalid("capabilities requested a different engine/backend/provider/device route")
    if request.requested_execution.configuration_id != "jax_grad":
        raise invalid("capabilities configuration_id must select jax_grad")
    destination = admit_outputs(
        request,
        directory,
        publication,
        {"capability_evidence": PROTOCOL_FORMAT},
    )[0]
    select_route_device(request.requested_execution)
    return destination


def _capability_anchor() -> TensorView:
    """Place the capability anchor on the selected route's device before any capability work.

    The GPU route keeps its existing anchor. The CPU route uses the start-up device check, as
    its PROTOCOL-001 device join requires: the anchor lands on the jax.devices("cpu")
    Device whose id is 0 and its kDLCPU storage is authenticated before any probe runs.
    """
    if jax_backend.selected_execution_device() is ROCM_DEVICE:
        return jax_backend.admit_host_array(np.asarray((0.0,), dtype=np.float32))
    return ordinary_runtime.create_device_anchor()


def _target_predicate_id(request: ParsedRequest) -> str:
    """The requested route's own registered target-identity predicate."""
    execution = request.requested_execution
    return (
        ".".join((execution.engine_id, execution.backend_id, execution.provider_id))
        + ".target_identity_observed"
    )


def execute_ordinary_capabilities(
    payload: bytes, directory: Path, report_path: Path
) -> EngineReport:
    """Publish owned observations with explicit missing proofs ."""
    request = parse_request(payload)
    directory = directory.absolute()
    publication = OrdinaryPublication(request.output_directory, directory, report_path)
    if recipe_declares_fp16(request):
        report = fp16_recipe_refusal_report(ordinary_report(request, (), None))
        publication.publish({}, serialize_report(report))
        return report
    artifacts: dict[Path, bytes] = {}
    created_payload_directory: Path | None = None
    try:
        destination = admit_capabilities(request, directory, publication)
        anchor = _capability_anchor()
        declaration = request.expected_outputs[0]
        captured = capture_public_capabilities(
            anchor,
            route_identity(request.requested_execution),
            declaration.path,
            tuple(sys.orig_argv),
        )
        verify_public_capture(request.requested_execution, captured)
        evidence_parent = PurePosixPath(declaration.path).parent
        sidecars: dict[Path, bytes] = {}
        for relative_path, payload_bytes in captured.payloads.items():
            sidecar_path = publication.destination(str(evidence_parent / relative_path), directory)
            sidecars[sidecar_path] = payload_bytes
        if sidecars:
            payload_dir = destination.parent / PAYLOAD_SUBDIRECTORY
            if not os.path.lexists(payload_dir):
                created_payload_directory = payload_dir
        reference = RequestArtifactReference(
            name=declaration.name,
            contract_id=declaration.contract_id,
            media_type=declaration.media_type,
            path=declaration.path,
            byte_count=str(len(captured.evidence)),
            sha256=hashlib.sha256(captured.evidence).hexdigest(),
        )
        report = replace(
            ordinary_report(request, (reference,), None),
            capabilities=freeze_protocol_json_object(captured.capabilities),
        )
        artifacts = {**sidecars, destination: captured.evidence}
    except CapabilityTargetNotObservedError as error:
        report = replace(
            ordinary_report(request, (), None),
            status="capability_refused",
            exit_code=5,
            refusal=CapabilityRefusal(
                reason_code="target_identity_not_observed",
                explanation=str(error),
                capability_predicate_id=_target_predicate_id(request),
                predicate_value=False,
            ),
        )
    except Exception as error:
        report = ordinary_report(request, (), classify_failure(error))
    try:
        publication.publish(artifacts, serialize_report(report))
    except BaseException:
        if created_payload_directory is not None:
            with suppress(OSError):
                created_payload_directory.rmdir()
        raise
    return report
