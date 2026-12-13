"""Ordinary graph-only/training init with exact lineage and report-last publication."""

from pathlib import Path

from kamerton_canonical.configuration import (
    InitializationInputError,
    decode_initialization_input,
)
from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import parse_request
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT

from kamerton_triton.engine import ParameterInitializationError, ParameterInitializationErrorCode

from ._init_admission import admit_initialization
from ._init_execution import execute_native_initialization, output_reference
from ._ordinary_artifacts import read_authenticated_artifact
from ._ordinary_errors import ForwardRequestError
from ._ordinary_execution import _report, classify_training_failure
from ._ordinary_publication import ForwardPublication


def execute_ordinary_init(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    """Publish exactly two or five mutually bound outputs, never a partial initialization."""

    request = parse_request(payload)
    directory = request_directory.absolute()
    publication = ForwardPublication(request.output_directory, directory, report_path)
    try:
        admission = admit_initialization(request, directory, publication)
        reference = request.inputs[0]
        seed_payload = read_authenticated_artifact(reference, directory, PROTOCOL_FORMAT)
        try:
            seed = decode_initialization_input(
                seed_payload,
                expected_byte_count=int(reference.byte_count),
                expected_sha256=reference.sha256,
            )
        except InitializationInputError as error:
            raise ForwardRequestError("io_or_format_error", 4, str(error)) from error
        payloads = execute_native_initialization(request, admission, seed)
        references = tuple(
            output_reference(request, item.name, payloads[item.name])
            for item in request.expected_outputs
        )
        artifacts = {
            path: payloads[item.name]
            for path, item in zip(admission.destinations, request.expected_outputs, strict=True)
        }
        report = _report(request, references, None)
        publication.publish(artifacts, serialize_report(report))
        return report
    except Exception as error:
        failure = classify_training_failure(error)
        if (
            isinstance(error, ParameterInitializationError)
            and error.code is ParameterInitializationErrorCode.NONFINITE_VALUE
        ):
            failure = ForwardRequestError("non_finite", 3, str(error))
        report = _report(request, (), failure)
        publication.publish({}, serialize_report(report))
        return report
