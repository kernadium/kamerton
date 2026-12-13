"""Prepared python_triton selftest execution/report publication; public activation is separate."""

from pathlib import Path

from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import parse_request

from .._ordinary_errors import ForwardRequestError, invalid, unsupported
from .._ordinary_execution import _report, classify_training_failure
from .._ordinary_publication import ForwardPublication
from ._private_fixture_execution import execute_private_fixtures
from ._private_fixture_inputs import PrivateFixtureInputs, require_fixture_execution
from ._selftest_report import create_selftest_report


def execute_ordinary_selftest(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    """Execute existing fixtures and publish only an inline report, never answer packs."""
    request = parse_request(payload)
    publication = ForwardPublication(
        request.output_directory, request_directory.absolute(), report_path
    )
    try:
        if (
            request.verb != "selftest"
            or request.configuration_json != b"{}"
            or request.inputs
            or request.expected_outputs
            or request.allow_substitution
        ):
            raise invalid(
                "selftest requires empty configuration, inputs and expected_outputs "
                "without substitution"
            )
        try:
            require_fixture_execution(request.requested_execution)
        except ValueError as error:
            raise unsupported("selftest.execution") from error
        try:
            inputs = PrivateFixtureInputs(Path(__file__).resolve().parents[7])
        except (OSError, ValueError) as error:
            raise ForwardRequestError("io_or_format_error", 4, str(error)) from error
        execution = execute_private_fixtures(inputs, (request.requested_execution,))
        report = create_selftest_report(request, inputs, execution)
    except Exception as error:
        report = _report(request, (), classify_training_failure(error))
    publication.publish({}, serialize_report(report))
    return report
