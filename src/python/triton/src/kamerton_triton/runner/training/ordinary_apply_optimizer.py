"""One isolated optimizer apply with authenticated gradients and report-last state publication."""

from pathlib import Path

from kamerton_canonical.runner.protocol.report_records import EngineReport
from kamerton_python_shared.runner.report_projection import (
    NativeReportBindings,
    execute_captured_request,
)
from kamerton_python_shared.training.apply_execution import ApplyExecutionBindings

from .._ordinary_admission import ForwardAdmission
from .._ordinary_execution import _declared_artifacts, _report, classify_training_failure
from .._ordinary_publication import ForwardPublication
from .._producer_identity import ProducerFacts, producer_facts
from ._apply_admission import admit_apply
from ._apply_execution import execute_apply
from ._apply_inputs import ApplyInputs, authenticate_apply_inputs


def execute_ordinary_apply_optimizer(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    bindings = ApplyExecutionBindings[
        ForwardAdmission, ApplyInputs, ProducerFacts, ForwardPublication
    ](
        admit=admit_apply,
        facts=producer_facts,
        inputs=authenticate_apply_inputs,
        execute=execute_apply,
        artifacts=_declared_artifacts,
        producer_changed="producer source/runtime changed during optimizer apply",
    )
    return execute_captured_request(
        payload,
        request_directory,
        report_path,
        bindings.capture,
        NativeReportBindings(ForwardPublication, _report, classify_training_failure),
    )
