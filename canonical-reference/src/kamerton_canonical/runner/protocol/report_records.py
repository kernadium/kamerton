"""Closed backend-free engine-report values and RFC 8785 serialization."""

import json
from dataclasses import dataclass
from typing import Any, Final, Literal, Never, cast, final

import rfc8785

from ...errors import CanonicalReferenceError
from .request_records import RequestArtifactReference, RequestedExecution

_OPERATION_NOT_IMPLEMENTED: Final = "operation_not_implemented"
_JSON_MEMBER_ITEM_COUNT: Final = 2
_MAXIMUM_PROTOCOL_JSON_DEPTH: Final = 64
_REPORT_STATUSES: Final = frozenset(
    {
        "success",
        "failed",
        "usage_or_configuration_error",
        "non_finite",
        "io_or_format_error",
        "capability_refused",
    }
)
_REPORT_EXIT_CODES: Final = frozenset({0, 1, 2, 3, 4, 5})

type ReportStatus = Literal[
    "success",
    "failed",
    "usage_or_configuration_error",
    "non_finite",
    "io_or_format_error",
    "capability_refused",
]
type ReportExitCode = Literal[0, 1, 2, 3, 4, 5]


@final
class ReportContractError(CanonicalReferenceError):
    """Refuse a value that cannot inhabit one immutable report DTO."""


@final
class ReportSerializationError(CanonicalReferenceError):
    """Refuse a report whose retained JSON is outside the RFC 8785 domain."""


def _contract_error(message: str) -> Never:
    raise ReportContractError(message)


def _is_protocol_json_value(value: object) -> bool:
    return value is None or type(value) in (
        bool,
        int,
        float,
        str,
        ProtocolJsonArray,
        ProtocolJsonObject,
    )


@final
@dataclass(frozen=True, slots=True)
class ProtocolJsonArray:
    """Own one immutable ordered array of already-frozen protocol JSON values."""

    values: tuple[ProtocolJsonValue, ...]

    def __post_init__(self) -> None:
        if type(self.values) is not tuple or not all(
            _is_protocol_json_value(value) for value in self.values
        ):
            _contract_error("protocol JSON arrays require an exact tuple of frozen values")


@final
@dataclass(frozen=True, slots=True)
class ProtocolJsonObject:
    """Own one immutable unique-name protocol JSON object."""

    members: tuple[tuple[str, ProtocolJsonValue], ...]

    def __post_init__(self) -> None:
        if type(self.members) is not tuple:
            _contract_error("protocol JSON object members must be an exact tuple")
        names: set[str] = set()
        for member in self.members:
            if (
                type(member) is not tuple
                or len(member) != _JSON_MEMBER_ITEM_COUNT
                or type(member[0]) is not str
                or not _is_protocol_json_value(member[1])
            ):
                _contract_error("protocol JSON object members must be frozen name-value pairs")
            if member[0] in names:
                _contract_error("protocol JSON object member names must be unique")
            names.add(member[0])


type ProtocolJsonValue = bool | int | float | str | ProtocolJsonArray | ProtocolJsonObject | None


def freeze_protocol_json(value: object) -> ProtocolJsonValue:
    """Take an immutable recursive snapshot of one ordinary JSON value."""

    return _freeze_protocol_json(value, depth=0, active_container_ids=set())


def _freeze_protocol_json(
    value: object,
    *,
    depth: int,
    active_container_ids: set[int],
) -> ProtocolJsonValue:
    if value is None or type(value) in (bool, int, float, str):
        return cast(ProtocolJsonValue, value)
    if type(value) not in (list, tuple, dict):
        _contract_error("protocol JSON contains a value outside the closed JSON types")
    if depth >= _MAXIMUM_PROTOCOL_JSON_DEPTH:
        _contract_error("protocol JSON nesting exceeds the implementation bound")
    container_identity = id(value)
    if container_identity in active_container_ids:
        _contract_error("protocol JSON containers must not be cyclic")
    active_container_ids.add(container_identity)
    try:
        if type(value) in (list, tuple):
            return ProtocolJsonArray(
                tuple(
                    _freeze_protocol_json(
                        item,
                        depth=depth + 1,
                        active_container_ids=active_container_ids,
                    )
                    for item in cast(list[object] | tuple[object, ...], value)
                )
            )
        return _freeze_protocol_json_object(
            cast(dict[object, object], value),
            depth=depth,
            active_container_ids=active_container_ids,
        )
    finally:
        active_container_ids.remove(container_identity)


def _freeze_protocol_json_object(
    value: dict[object, object],
    *,
    depth: int,
    active_container_ids: set[int],
) -> ProtocolJsonObject:
    members: list[tuple[str, ProtocolJsonValue]] = []
    for name, item in value.items():
        if type(name) is not str:
            _contract_error("protocol JSON object member names must be strings")
        members.append(
            (
                name,
                _freeze_protocol_json(
                    item,
                    depth=depth + 1,
                    active_container_ids=active_container_ids,
                ),
            )
        )
    return ProtocolJsonObject(tuple(members))


def freeze_protocol_json_object(value: object) -> ProtocolJsonObject:
    """Take an immutable recursive snapshot of one ordinary JSON object."""

    frozen = freeze_protocol_json(value)
    if type(frozen) is not ProtocolJsonObject:
        _contract_error("protocol JSON report members must be objects")
    return frozen


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ProtocolError:
    """Own one closed operation-error variant."""

    reason_code: str
    message: str
    reached_route: str | None = None

    def __post_init__(self) -> None:
        if type(self.reason_code) is not str or not self.reason_code.strip():
            _contract_error("protocol error reason_code must be a nonempty string")
        if type(self.message) is not str or not self.message.strip():
            _contract_error("protocol error message must be a nonempty string")
        operation_not_implemented = self.reason_code == _OPERATION_NOT_IMPLEMENTED
        reached_route_present = type(self.reached_route) is str and bool(self.reached_route.strip())
        if operation_not_implemented and not reached_route_present:
            _contract_error("operation_not_implemented requires a nonempty reached_route")
        if not operation_not_implemented and self.reached_route is not None:
            _contract_error("reached_route is reserved for operation_not_implemented")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class CapabilityRefusal:
    """Represent one false capability predicate without deciding its registration."""

    reason_code: str
    explanation: str
    capability_predicate_id: str
    predicate_value: bool

    def __post_init__(self) -> None:
        fields = (self.reason_code, self.explanation, self.capability_predicate_id)
        if any(type(value) is not str or not value.strip() for value in fields):
            _contract_error("capability refusal string fields must be nonempty")
        if type(self.predicate_value) is not bool or self.predicate_value:
            _contract_error("capability refusal predicate_value must be exactly false")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class EngineReport:
    """Own the exact fourteen-field protocol report without performing admission."""

    contract_id: str
    request_id: str
    request_sha256: str
    verb: str
    status: ReportStatus
    exit_code: ReportExitCode
    requested_execution: RequestedExecution
    resolved_execution: RequestedExecution
    inputs: tuple[RequestArtifactReference, ...]
    outputs: tuple[RequestArtifactReference, ...]
    refusal: CapabilityRefusal | None
    error: ProtocolError | None
    capabilities: ProtocolJsonObject | None
    provenance: ProtocolJsonObject

    def __post_init__(self) -> None:
        _validate_engine_report(self)


def _validate_engine_report(value: object) -> None:
    report = cast(Any, value)
    strings = (
        report.contract_id,
        report.request_id,
        report.request_sha256,
        report.verb,
    )
    if any(type(item) is not str for item in strings):
        _contract_error("engine report scalar fields have invalid runtime types")
    _validate_report_status_and_exit(report.status, report.exit_code)
    if (
        type(report.requested_execution) is not RequestedExecution
        or type(report.resolved_execution) is not RequestedExecution
    ):
        _contract_error("engine report executions require exact RequestedExecution values")
    for role, artifacts in (("inputs", report.inputs), ("outputs", report.outputs)):
        if type(artifacts) is not tuple or not all(
            type(artifact) is RequestArtifactReference for artifact in artifacts
        ):
            _contract_error(f"engine report {role} require exact immutable artifact tuples")
    if report.refusal is not None and type(report.refusal) is not CapabilityRefusal:
        _contract_error("engine report refusal has an invalid runtime type")
    if report.error is not None and type(report.error) is not ProtocolError:
        _contract_error("engine report error has an invalid runtime type")
    if report.capabilities is not None and type(report.capabilities) is not ProtocolJsonObject:
        _contract_error("engine report capabilities must be a frozen JSON object or null")
    if type(report.provenance) is not ProtocolJsonObject:
        _contract_error("engine report provenance must be a frozen JSON object")


def _validate_report_status_and_exit(status: object, exit_code: object) -> None:
    if type(status) is not str or type(exit_code) is not int:
        _contract_error("engine report scalar fields have invalid runtime types")
    if status not in _REPORT_STATUSES:
        _contract_error("engine report status is outside the closed status set")
    if exit_code not in _REPORT_EXIT_CODES:
        _contract_error("engine report exit_code is outside the closed exit set")


def _json_value(
    value: ProtocolJsonValue,
    *,
    depth: int = 0,
    active_container_ids: set[int] | None = None,
) -> object:
    if type(value) not in (ProtocolJsonArray, ProtocolJsonObject):
        return value
    if depth >= _MAXIMUM_PROTOCOL_JSON_DEPTH:
        raise ReportSerializationError("protocol JSON nesting exceeds the serialization bound")
    active = set() if active_container_ids is None else active_container_ids
    container_identity = id(value)
    if container_identity in active:
        raise ReportSerializationError("protocol JSON serialization cannot traverse a cycle")
    active.add(container_identity)
    try:
        if type(value) is ProtocolJsonArray:
            return [
                _json_value(item, depth=depth + 1, active_container_ids=active)
                for item in value.values
            ]
        if type(value) is ProtocolJsonObject:
            return {
                name: _json_value(item, depth=depth + 1, active_container_ids=active)
                for name, item in value.members
            }
        raise ReportSerializationError("protocol JSON contains an invalid frozen value")
    finally:
        active.remove(container_identity)


def _execution_document(execution: RequestedExecution) -> dict[str, object]:
    return {
        "engine_id": execution.engine_id,
        "backend_id": execution.backend_id,
        "provider_id": execution.provider_id,
        "configuration_id": execution.configuration_id,
        "target_id": execution.target_id,
        "device_id": execution.device_id,
        "master_dtype": execution.master_dtype,
        "compute_dtype": execution.compute_dtype,
        "accumulation_dtype": execution.accumulation_dtype,
        "storage_dtype": execution.storage_dtype,
        "materialization_permission": execution.materialization_permission,
    }


def _artifact_document(reference: RequestArtifactReference) -> dict[str, object]:
    return {
        "name": reference.name,
        "contract_id": reference.contract_id,
        "media_type": reference.media_type,
        "path": reference.path,
        "byte_count": reference.byte_count,
        "sha256": reference.sha256,
    }


def _refusal_document(refusal: CapabilityRefusal) -> dict[str, object]:
    return {
        "reason_code": refusal.reason_code,
        "explanation": refusal.explanation,
        "capability_predicate_id": refusal.capability_predicate_id,
        "predicate_value": refusal.predicate_value,
    }


def _error_document(error: ProtocolError) -> dict[str, object]:
    document: dict[str, object] = {
        "reason_code": error.reason_code,
        "message": error.message,
    }
    if error.reached_route is not None:
        document["reached_route"] = error.reached_route
    return document


def serialize_report(report: EngineReport) -> bytes:
    """Serialize one typed report to exact RFC 8785 bytes without admitting it."""

    if type(report) is not EngineReport:
        raise ReportSerializationError("serialize_report requires an exact EngineReport")
    try:
        document = {
            "contract_id": report.contract_id,
            "request_id": report.request_id,
            "request_sha256": report.request_sha256,
            "verb": report.verb,
            "status": report.status,
            "exit_code": report.exit_code,
            "requested_execution": _execution_document(report.requested_execution),
            "resolved_execution": _execution_document(report.resolved_execution),
            "inputs": [_artifact_document(reference) for reference in report.inputs],
            "outputs": [_artifact_document(reference) for reference in report.outputs],
            "refusal": None if report.refusal is None else _refusal_document(report.refusal),
            "error": None if report.error is None else _error_document(report.error),
            "capabilities": (
                None if report.capabilities is None else _json_value(report.capabilities)
            ),
            "provenance": _json_value(report.provenance),
        }
        return rfc8785.dumps(cast(Any, document))
    except ReportSerializationError:
        raise
    except (ValueError, RecursionError) as error:
        raise ReportSerializationError(
            "engine report is outside the finite RFC 8785 JSON domain"
        ) from error


def _report_fields(value: object, *, strings: bool = False) -> dict[str, Any]:
    if type(value) is not dict:
        _contract_error("persisted report record must be an object")
    if strings and any(type(item) is not str for item in value.values()):
        _contract_error("persisted report record fields must be strings")
    return cast(dict[str, Any], value)


def deserialize_report(payload: bytes) -> EngineReport:
    """Invert the writer's representation only; caller owns bounded IO and semantic admission."""

    if type(payload) is not bytes:
        _contract_error("deserialize_report requires exact immutable bytes")
    try:
        document = _report_fields(json.loads(payload))
        for name in ("requested_execution", "resolved_execution"):
            document[name] = RequestedExecution(**_report_fields(document[name], strings=True))
        for name in ("inputs", "outputs"):
            if type(document[name]) is not list:
                _contract_error("persisted report artifact collection must be an array")
            document[name] = tuple(
                RequestArtifactReference(**_report_fields(item, strings=True))
                for item in document[name]
            )
        for name, kind in (("error", ProtocolError), ("refusal", CapabilityRefusal)):
            document[name] = (
                None if document[name] is None else kind(**_report_fields(document[name]))
            )
        document["provenance"] = freeze_protocol_json_object(document["provenance"])
        if document["capabilities"] is not None:
            document["capabilities"] = freeze_protocol_json_object(document["capabilities"])
        report = EngineReport(**document)
        if serialize_report(report) != payload:
            _contract_error("persisted report must contain exact canonical JSON")
    except (ReportContractError, ReportSerializationError) as error:
        raise ReportContractError(str(error)) from error
    except (TypeError, KeyError, ValueError, OverflowError, RecursionError) as error:
        raise ReportContractError("persisted report fields or JSON encoding are invalid") from error
    return report


__all__ = [
    "CapabilityRefusal",
    "EngineReport",
    "ProtocolError",
    "ProtocolJsonArray",
    "ProtocolJsonObject",
    "ProtocolJsonValue",
    "ReportContractError",
    "ReportExitCode",
    "ReportSerializationError",
    "ReportStatus",
    "deserialize_report",
    "freeze_protocol_json",
    "freeze_protocol_json_object",
    "serialize_report",
]
