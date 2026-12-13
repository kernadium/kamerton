"""IREE-owned resident session adapter over ExportedResidentSession."""

from __future__ import annotations

from pathlib import Path

from kamerton_canonical.runner.protocol.protocol_records import OrdinaryArtifactTransaction
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.ordinary_session import (
    PreparedSession,
    SessionContext,
    SessionFailurePolicy,
    authenticated_session_source,
    parse_session_request,
    run_session_command,
)
from kamerton_python_shared.runner.session_wire import SessionOpen

from ..kernels.native_ports import NativeDeviceArray
from ..kernels.route_evidence import IreeRouteEvidence
from .ordinary_admission import admit_configuration
from .ordinary_graph import (
    PreparedExportedForwardSequence,
    capture_forward_sequence_payloads,
    prepare_forward_sequence,
)
from .ordinary_identity import _ROOTS, current_producer_expectations, current_producer_facts
from .ordinary_lifecycle import (
    CapturedLifecycleExecution,
    PreparedExportedTraining,
    captured_lifecycle_report,
)
from .ordinary_report import (
    GraphSourceFormatError,
    captured_output_references,
    graph_report,
    output_destinations,
)
from .ordinary_route import GraphAdmissionError, private_route_expectation
from .ordinary_state_codec import prepare_training_inputs


def _source(directory: Path) -> dict[str, object]:
    return authenticated_session_source(
        lambda: Path(__file__).resolve().parents[6], "python_iree", _ROOTS, directory
    )


def _forward(
    opening: SessionOpen,
    request: ParsedRequest,
    directory: Path,
    context: SessionContext,
    publication: OrdinaryArtifactTransaction,
) -> PreparedSession:
    admitted = admit_configuration(
        opening.request_bytes, "forward", private_route_expectation(request)
    )
    destinations = output_destinations(request, directory, publication)
    inputs = prepare_forward_sequence(admitted, directory, session=True)
    expectations = current_producer_expectations()
    operation = PreparedExportedForwardSequence(inputs, session=True)

    def publish(result: tuple[NativeDeviceArray, IreeRouteEvidence]) -> EngineReport:
        payloads = capture_forward_sequence_payloads(inputs, result)
        outputs = captured_output_references(admitted.request, payloads)
        if current_producer_expectations() != expectations:
            raise RuntimeError("ordinary session source/runtime changed before publication")
        report = graph_report(admitted.request, outputs)
        publication.publish(
            {destinations[name]: data for name, data in payloads.items()}, serialize_report(report)
        )
        return report

    return context.bind_forward(operation, publish)


def _training(
    opening: SessionOpen,
    request: ParsedRequest,
    directory: Path,
    context: SessionContext,
    publication: OrdinaryArtifactTransaction,
) -> PreparedSession:
    admitted = admit_configuration(
        opening.request_bytes, "train", private_route_expectation(request)
    )
    destinations = output_destinations(request, directory, publication)
    expectations = current_producer_expectations()
    facts = current_producer_facts()
    inputs = prepare_training_inputs(
        admitted, directory, facts, session_work_limit=opening.work_limit
    )
    operation = PreparedExportedTraining(inputs)

    def publish(capture: CapturedLifecycleExecution) -> EngineReport:
        if current_producer_expectations() != expectations:
            raise RuntimeError("ordinary session source/runtime changed before publication")
        artifacts, report = captured_lifecycle_report(inputs, capture, destinations, facts)
        publication.publish(artifacts, serialize_report(report))
        return report

    return context.bind_training(operation, publish, cyclic=inputs.cyclic)


def _prepare(
    verb: str, opening: SessionOpen, directory: Path, report_path: Path
) -> PreparedSession:
    request = parse_session_request(opening, verb, GraphAdmissionError)
    publication = OrdinaryArtifactTransaction(request.output_directory, directory, report_path)
    context = SessionContext(
        _source(directory),
        lambda: _source(directory),
        report_path=publication.report,
        directory=directory,
    )
    prepare = _forward if verb == "forward" else _training
    return prepare(opening, request, directory, context, publication)


_failure = SessionFailurePolicy[Exception](
    OrdinaryArtifactTransaction,
    GraphAdmissionError,
    GraphSourceFormatError,
    lambda _request, error: error,
    lambda request, failure: graph_report(request, (), error=failure),
).publish


def run(arguments: list[str]) -> int:
    """Keep one resident ExportedResidentSession lifetime until final-state publication."""
    return run_session_command(
        arguments,
        lambda opening, directory, report: _prepare(arguments[0], opening, directory, report),
        _failure,
    )
