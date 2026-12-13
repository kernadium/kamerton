"""Honest PROTOCOL-001 outcome for registered ordinary verbs this Triton unit does not implement.

PROTOCOL-001 answers a registered operation that an engine has not implemented with status
``failed``, exit 1 and ``operation_not_implemented`` naming the reached route (here the verb). That
reason is never a caller error (exit 2) and never a capability refusal (exit 5): no capability
predicate exists to evaluate false. Admission is envelope-only; the route reads no input
artifact, performs no numerical work and publishes nothing except its create-once report.
"""

from pathlib import Path
from typing import Final

from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_CONTRACT

from ._ordinary_errors import ForwardRequestError, invalid
from ._ordinary_execution import _classify, _report
from ._ordinary_publication import ForwardPublication

# Current PROTOCOL-001 ordinary verb table, in protected contract order.
# Benchmark is not an engine verb; the process boundary rejects it.
PROTOCOL_ORDINARY_VERBS: Final = (
    "capabilities",
    "init",
    "forward",
    "backward",
    "backward-from-cache",
    "apply-optimizer",
    "train-step",
    "train",
    "inspect",
    "reset-neurons",
    "dump-activations",
    "selftest",
)


def unimplemented_outcome(request: ParsedRequest, verb: str) -> ForwardRequestError:
    """Keep envelope errors in their usage class; otherwise name the unimplemented route."""

    if request.contract_id != PROTOCOL_CONTRACT or request.verb != verb:
        return invalid(f"only the current {verb} request is accepted")
    if not request.request_id or not request.configuration_is_object:
        return invalid(f"{verb} requires a request identity and explicit configuration object")
    return ForwardRequestError(
        "failed", 1, f"this python_triton unit does not implement the {verb} operation", verb
    )


def execute_unimplemented_operation(
    payload: bytes, request_directory: Path, report_path: Path, *, verb: str
) -> EngineReport:
    """Commit the report-first failed outcome for one registered but unimplemented verb.

    Malformed envelopes and unusable report destinations raise before a valid report can exist.
    """

    if verb not in PROTOCOL_ORDINARY_VERBS:
        raise ValueError("an unregistered verb is a usage error, never an unimplemented operation")
    request = parse_request(payload)
    publication = ForwardPublication(
        request.output_directory, request_directory.absolute(), report_path
    )
    try:
        report = _report(request, (), unimplemented_outcome(request, verb))
        publication.publish({}, serialize_report(report))
    # PROTOCOL-001 operation_failure.report_first_exit_rule: once the report destination is
    # pinned, every Exception becomes a classified report; only BaseException escapes.
    except Exception as error:
        report = _report(request, (), _classify(error))
        publication.publish({}, serialize_report(report))
    return report


__all__ = [
    "PROTOCOL_ORDINARY_VERBS",
    "execute_unimplemented_operation",
    "unimplemented_outcome",
]
