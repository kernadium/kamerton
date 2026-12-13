"""The original ordinary report projection; engines retain failure and execution-route decisions."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Protocol

from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ProtocolError,
    ReportExitCode,
    ReportStatus,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    RequestedExecution,
    parse_request,
)


class _NativeFailure(Protocol):
    @property
    def reached_route(self) -> str | None: ...

    @property
    def status(self) -> ReportStatus: ...

    @property
    def exit_code(self) -> ReportExitCode: ...


class _ReportPublication(Protocol):
    def publish(self, artifacts: Mapping[Path, bytes], report: bytes) -> None: ...


class _ArtifactTransaction(Protocol):
    def destination(self, declaration: str, request_directory: Path) -> Path: ...

    def publish(self, artifacts: Mapping[Path, bytes], report: bytes) -> None: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ArtifactTransactionPolicy:
    """Engine-bound canonical artifact transaction constructor and failure policy."""

    open_transaction: Callable[[str, Path, Path], _ArtifactTransaction]
    transaction_error: type[Exception]
    invalid: Callable[[str], Exception]


class ArtifactPublicationAdapter:
    """Delegate byte staging and report-last publication while retaining engine error policy."""

    _policy: ClassVar[ArtifactTransactionPolicy]

    def __init__(self, directory: str, request_directory: Path, report_path: Path) -> None:
        policy = self._policy
        try:
            self._transaction = policy.open_transaction(directory, request_directory, report_path)
        except policy.transaction_error as error:
            raise policy.invalid(str(error)) from error

    def destination(self, declaration: str, request_directory: Path) -> Path:
        """Admit a declared destination under the pinned output directory."""

        policy = self._policy
        try:
            return self._transaction.destination(declaration, request_directory)
        except policy.transaction_error as error:
            raise policy.invalid(str(error)) from error

    def publish(self, artifacts: Mapping[Path, bytes], report: bytes) -> None:
        """Publish engine-owned artifacts and commit the report last."""

        policy = self._policy
        try:
            self._transaction.publish(artifacts, report)
        except policy.transaction_error as error:
            raise policy.invalid(str(error)) from error


def recipe_declares_fp16(request: ParsedRequest) -> bool:
    """Inspect only the requested and canonical configuration execution dtype slots."""
    fields = ("master_dtype", "compute_dtype", "accumulation_dtype", "storage_dtype")
    selected = request.requested_execution
    if any(getattr(selected, field) == "fp16" for field in fields):
        return True
    configuration = json.loads(request.configuration_json)
    if not isinstance(configuration, dict):
        return False
    execution = configuration.get("execution_configuration")
    return isinstance(execution, dict) and any(execution.get(field) == "fp16" for field in fields)


def fp16_recipe_refusal_report(report: EngineReport) -> EngineReport:
    """Fixed error projection; each engine owns when this applies."""
    return replace(
        report,
        status="usage_or_configuration_error",
        exit_code=2,
        error=ProtocolError(
            reason_code="fp16_not_in_training_recipe",
            message="The recipe uses BF16 with FP32 master weights",
        ),
        refusal=None,
        capabilities=None,
        outputs=(),
    )


@dataclass(frozen=True, slots=True)
class OrdinaryOperationCapture:
    """Actual native bytes and metadata, without independent admission authority."""

    artifacts: Mapping[Path, bytes]
    outputs: tuple[RequestArtifactReference, ...]
    provenance: dict[str, object]


@dataclass(frozen=True, slots=True)
class NativeReportBindings[Publication: _ReportPublication, Failure: _NativeFailure]:
    publication: Callable[[str, Path, Path], Publication]
    report: Callable[
        [ParsedRequest, tuple[RequestArtifactReference, ...], Failure | None], EngineReport
    ]
    classify: Callable[[Exception], Failure]


def execute_captured_request[Publication: _ReportPublication, Failure: _NativeFailure](
    payload: bytes,
    directory: Path,
    report_path: Path,
    capture: Callable[[ParsedRequest, Path, Publication], OrdinaryOperationCapture],
    reporting: NativeReportBindings[Publication, Failure],
) -> EngineReport:
    """Keep request parsing and destination pinning outside the report-first execution boundary."""

    request = parse_request(payload)
    directory = directory.absolute()
    publication = reporting.publication(request.output_directory, directory, report_path)
    return publish_captured_operation(
        request,
        publication,
        lambda: capture(request, directory, publication),
        reporting.report,
        reporting.classify,
    )


def publish_captured_operation[Failure: _NativeFailure](
    request: ParsedRequest,
    publication: _ReportPublication,
    capture: Callable[[], OrdinaryOperationCapture],
    report: Callable[
        [ParsedRequest, tuple[RequestArtifactReference, ...], Failure | None], EngineReport
    ],
    classify: Callable[[Exception], Failure],
) -> EngineReport:
    """Keep the original report-first Exception boundary around native execution and publication."""

    try:
        captured = capture()
        result = replace(
            report(request, captured.outputs, None),
            provenance=freeze_protocol_json_object(captured.provenance),
        )
        publication.publish(captured.artifacts, serialize_report(result))
        return result
    except Exception as error:
        result = report(request, (), classify(error))
        publication.publish({}, serialize_report(result))
        return result


def ordinary_capture_provenance(
    source_configuration_sha256: str | None,
    snapshots: list[dict[str, object]],
) -> dict[str, object]:
    """Project only the existing reset/cache provenance slots from actual captured facts."""

    return {
        "snapshots": snapshots,
        "train_steps": [],
        "selftest": None,
        "update_evidence": None,
        "source_state_configuration_sha256": source_configuration_sha256,
    }


def ordinary_operation_report(
    request: ParsedRequest,
    outputs: tuple[RequestArtifactReference, ...],
    failure: _NativeFailure | None,
    protocol_contract: str,
    resolve: Callable[[ParsedRequest], RequestedExecution],
) -> EngineReport:
    """Project actual native outcome only, with the unchanged empty provenance slots."""

    error = (
        None
        if failure is None
        else ProtocolError(
            reason_code="operation_not_implemented" if failure.reached_route else failure.status,
            message=str(failure),
            reached_route=failure.reached_route,
        )
    )
    return EngineReport(
        contract_id=protocol_contract,
        request_id=request.request_id,
        request_sha256=request.request_sha256,
        verb=request.verb,
        status="success" if failure is None else failure.status,
        exit_code=0 if failure is None else failure.exit_code,
        requested_execution=request.requested_execution,
        resolved_execution=resolve(request),
        inputs=request.inputs,
        outputs=outputs,
        refusal=None,
        error=error,
        capabilities=None,
        provenance=freeze_protocol_json_object(
            {
                "snapshots": [],
                "train_steps": [],
                "selftest": None,
                "update_evidence": None,
                "source_state_configuration_sha256": None,
            }
        ),
    )
