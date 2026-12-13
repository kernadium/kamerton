"""JAX-owned preparation and publication callbacks for the one Python session adapter."""

from pathlib import Path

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

from ._ordinary_errors import OrdinaryRequestError, invalid
from ._ordinary_graph import admit_graph
from ._ordinary_publication import OrdinaryPublication
from ._ordinary_report import classify_failure, ordinary_report
from ._producer_identity import _SOURCE_ROOTS, _repository_root, producer_facts
from .graph.forward_sequence_execution import PreparedForwardSequence
from .graph.ordinary_forward import publish_prediction
from .training._training_inputs import admit_training, authenticate_training_inputs
from .training.ordinary_training import training_result_publisher
from .training.prepared_training import PreparedTraining


def _source(directory: Path) -> dict[str, object]:
    return authenticated_session_source(_repository_root, "python_jax", _SOURCE_ROOTS, directory)


def _prepare_forward(
    request: ParsedRequest,
    directory: Path,
    publication: OrdinaryPublication,
    context: SessionContext,
) -> PreparedSession:
    admission = admit_graph(request, directory, publication, "forward")
    forward = PreparedForwardSequence(request, admission, directory, session=True)
    return context.bind_forward(
        forward,
        lambda output: publish_prediction(request, admission, output, publication),
    )


def _prepare_train(
    opening: SessionOpen,
    request: ParsedRequest,
    directory: Path,
    publication: OrdinaryPublication,
    context: SessionContext,
) -> PreparedSession:
    admission = admit_training(
        request, directory, publication, session_work_limit=opening.work_limit
    )
    inputs = authenticate_training_inputs(
        request,
        admission,
        directory,
        session_work_limit=opening.work_limit,
    )
    facts = producer_facts()
    training = PreparedTraining(admission, inputs)
    try:
        training.__enter__()
    except BaseException:
        training.close()
        raise
    publisher = training_result_publisher(request, admission, inputs, facts, publication)
    return context.bind_training(training, publisher, cyclic=inputs.cyclic)


def _prepare(
    verb: str, opening: SessionOpen, directory: Path, report_path: Path
) -> PreparedSession:
    request = parse_session_request(opening, verb, invalid)
    publication = OrdinaryPublication(request.output_directory, directory, report_path)
    context = SessionContext(
        _source(directory),
        lambda: _source(directory),
        report_path=report_path,
        directory=directory,
    )
    if verb == "forward":
        return _prepare_forward(request, directory, publication, context)
    return _prepare_train(opening, request, directory, publication, context)


_failure = SessionFailurePolicy(
    OrdinaryPublication,
    invalid,
    lambda message: OrdinaryRequestError("io_or_format_error", 4, message),
    lambda _request, error: classify_failure(error),
    lambda request, failure: ordinary_report(request, (), failure),
).publish


def run(arguments: list[str]) -> int:
    """Use ordinary native owners for every chunk; no clocks or alternate numerical path."""
    return run_session_command(
        arguments,
        lambda opening, directory, report: _prepare(arguments[0], opening, directory, report),
        _failure,
    )
