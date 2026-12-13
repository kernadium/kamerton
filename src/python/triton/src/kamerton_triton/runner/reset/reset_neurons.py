"""PROTOCOL-001 ``reset-neurons`` for python_triton state without prior reset history, report-last.

The route admits the closed reset envelope, authenticates every artifact, the request-local
selection and the complete current state/lineage joins, applies one Triton-owned reset action
(Triton reset material, authentication, ledger advance and generation), then publishes the four
mutually bound next-state artifacts and the produced neuron reset event in one create-once
transaction with the report last. Later optimizer state uses its authenticated producer report;
historical reset events authenticate the ledger without executing or mutating the prior action.
"""

from pathlib import Path

from kamerton_canonical.runner.protocol.report_records import EngineReport
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.report_projection import (
    NativeReportBindings,
    execute_captured_request,
)
from kamerton_python_shared.training.reset_execution import ResetExecutionBindings

from .._ordinary_execution import _report, classify_training_failure
from .._ordinary_publication import ForwardPublication
from ._reset_admission import RESET_NEURONS_VERB, ResetAdmission, admit_reset_neurons
from ._reset_execution import execute_native_reset
from ._reset_inputs import ResetInputs, authenticate_reset_inputs
from ._reset_outputs import reset_outputs


def execute_reset_neurons(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    """Publish one new reset after authenticating initial or later state and reset history."""

    bindings = ResetExecutionBindings[ResetAdmission, ResetInputs, object, ForwardPublication](
        admit=admit_reset_neurons,
        inputs=authenticate_reset_inputs,
        capture_native=_capture_native,
        source_configuration=lambda inputs: inputs.state.descriptor.configuration_sha256,
        recheck_producer=None,
    )
    return execute_captured_request(
        payload,
        request_directory,
        report_path,
        bindings.capture,
        NativeReportBindings(ForwardPublication, _report, classify_training_failure),
    )


def _capture_native(
    request: ParsedRequest,
    admission: ResetAdmission,
    inputs: ResetInputs,
) -> tuple[dict[Path, bytes], tuple[RequestArtifactReference, ...]]:
    native = execute_native_reset(admission, inputs)
    captured = reset_outputs(request, admission, inputs, native)
    return captured.artifacts, captured.references


__all__ = ["RESET_NEURONS_VERB", "execute_reset_neurons"]
