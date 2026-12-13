"""Triton-owned ordinary forward and train preparation behind the shared family session loop."""

from pathlib import Path

from kamerton_python_shared.runner.ordinary_session import (
    PreparedSession,
    SessionContext,
    SessionFailurePolicy,
    authenticated_session_source,
    parse_session_request,
    run_session_command,
)
from kamerton_python_shared.runner.session_wire import SessionOpen

from ._ordinary_admission import admit_forward
from ._ordinary_errors import ForwardRequestError, invalid
from ._ordinary_execution import _classify, _report, classify_training_failure
from ._ordinary_publication import ForwardPublication
from ._producer_identity import _SOURCE_ROOTS, _repository_root, producer_facts
from .graph._forward_sequence import PreparedForwardSequence
from .graph.ordinary_forward import publish_prediction
from .training._train_sequence_admission import admit_train
from .training._train_sequence_execution import PreparedTraining
from .training._train_sequence_inputs import authenticate_train_sequence
from .training.ordinary_train import publish_training_result


def _source(directory: Path) -> dict[str, object]:
    return authenticated_session_source(_repository_root, "python_triton", _SOURCE_ROOTS, directory)


def _prepare(
    verb: str, opening: SessionOpen, directory: Path, report_path: Path
) -> PreparedSession:
    request = parse_session_request(opening, verb, invalid)
    publication = ForwardPublication(request.output_directory, directory, report_path)
    context = SessionContext(
        _source(directory),
        lambda: _source(directory),
        report_path=report_path,
        directory=directory,
    )
    if verb == "forward":
        admission = admit_forward(request, directory, publication)
        forward = PreparedForwardSequence(request, admission, directory, session=True)
        return context.bind_forward(
            forward,
            lambda output: publish_prediction(request, admission, output, publication),
        )
    training_admission = admit_train(
        request, directory, publication, session_work_limit=opening.work_limit
    )
    inputs = authenticate_train_sequence(
        request,
        training_admission,
        directory,
        session_work_limit=opening.work_limit,
    )
    facts = producer_facts()
    training = PreparedTraining(request, training_admission, inputs)
    return context.bind_training(
        training,
        lambda output: publish_training_result(request, inputs, facts, output, publication),
        cyclic=inputs.cyclic,
    )


_failure = SessionFailurePolicy(
    ForwardPublication,
    invalid,
    lambda message: ForwardRequestError("io_or_format_error", 4, message),
    lambda request, error: (
        classify_training_failure(error) if request.verb == "train" else _classify(error)
    ),
    lambda request, failure: _report(request, (), failure),
).publish


def run(arguments: list[str]) -> int:
    """Keep every session forward and train on the ordinary prepared execution path."""
    return run_session_command(
        arguments,
        lambda opening, directory, report: _prepare(arguments[0], opening, directory, report),
        _failure,
    )
