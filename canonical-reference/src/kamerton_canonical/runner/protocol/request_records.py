"""Backend-free strict protocol request envelope records and admission."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal, Never, cast, final

import rfc8785

from ...configuration.json_fields import reject_duplicate_json_keys
from ...errors import CanonicalReferenceError

_MAXIMUM_REQUEST_BYTE_COUNT: Final = 16 * 1024 * 1024
_MAXIMUM_REQUEST_JSON_DEPTH: Final = 64
_REQUEST_FIELDS: Final = frozenset(
    {
        "allow_substitution",
        "configuration",
        "contract_id",
        "expected_outputs",
        "inputs",
        "output_directory",
        "request_id",
        "requested_execution",
        "verb",
    }
)
_REQUESTED_EXECUTION_FIELDS: Final = frozenset(
    {
        "accumulation_dtype",
        "backend_id",
        "compute_dtype",
        "configuration_id",
        "device_id",
        "engine_id",
        "master_dtype",
        "materialization_permission",
        "provider_id",
        "storage_dtype",
        "target_id",
    }
)
_REQUEST_INPUT_FIELDS: Final = frozenset(
    {"byte_count", "contract_id", "media_type", "name", "path", "sha256"}
)
_REQUEST_OUTPUT_FIELDS: Final = frozenset({"contract_id", "media_type", "name", "path"})

type RequestParseFailureClass = Literal["io_or_format_error", "usage_or_configuration_error"]


@final
class RequestParseError(CanonicalReferenceError):
    """Refuse malformed bytes or a value outside the closed request envelope schema."""

    __slots__ = ("failure_class",)

    def __init__(self, message: str, *, failure_class: RequestParseFailureClass) -> None:
        super().__init__(message)
        self.failure_class = failure_class


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class RequestedExecution:
    """Own the requested execution strings without performing route admission."""

    engine_id: str
    backend_id: str
    provider_id: str
    configuration_id: str
    target_id: str
    device_id: str
    master_dtype: str
    compute_dtype: str
    accumulation_dtype: str
    storage_dtype: str
    materialization_permission: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class RequestArtifactReference:
    """Own one input declaration whose referenced bytes await runner authentication."""

    name: str
    contract_id: str
    media_type: str
    path: str
    byte_count: str
    sha256: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class RequestOutputDeclaration:
    """Own one expected-output declaration awaiting runner publication planning."""

    name: str
    contract_id: str
    media_type: str
    path: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ParsedRequest:
    """Own one parsed envelope and its RFC 8785 request identity without admitting a route."""

    contract_id: str
    request_id: str
    verb: str
    output_directory: str
    requested_execution: RequestedExecution
    allow_substitution: bool
    configuration_json: bytes
    configuration_is_object: bool
    inputs: tuple[RequestArtifactReference, ...]
    expected_outputs: tuple[RequestOutputDeclaration, ...]
    canonical_json: bytes
    request_sha256: str


def _request_format_error(message: str) -> Never:
    raise RequestParseError(message, failure_class="io_or_format_error")


def _request_schema_error(message: str) -> Never:
    raise RequestParseError(message, failure_class="usage_or_configuration_error")


def _reject_request_nonfinite(value: str) -> Never:
    _request_format_error(f"request contains a non-finite JSON number: {value}")


def _request_object_without_duplicates(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    return reject_duplicate_json_keys(
        pairs,
        message_prefix="request contains a duplicate JSON field",
        error_factory=lambda message: RequestParseError(
            message, failure_class="io_or_format_error"
        ),
    )


def _require_request_json_depth(payload: bytes) -> None:
    depth = 0
    in_string = False
    escaped = False
    for byte in payload:
        if in_string:
            if escaped:
                escaped = False
            elif byte == ord("\\"):
                escaped = True
            elif byte == ord('"'):
                in_string = False
        elif byte == ord('"'):
            in_string = True
        elif byte in (ord("{"), ord("[")):
            depth += 1
            if depth > _MAXIMUM_REQUEST_JSON_DEPTH:
                _request_format_error("request JSON nesting exceeds the implementation bound")
        elif byte in (ord("}"), ord("]")):
            depth -= 1


def _decode_request_document(payload: bytes) -> tuple[object, bytes]:
    if payload.startswith(b"\xef\xbb\xbf"):
        _request_format_error("request JSON must not have a UTF-8 BOM")
    _require_request_json_depth(payload)
    try:
        serialized = payload.decode("utf-8", errors="strict")
        decoded = cast(
            object,
            json.loads(
                serialized,
                object_pairs_hook=_request_object_without_duplicates,
                parse_constant=_reject_request_nonfinite,
            ),
        )
    except RequestParseError:
        raise
    except (ValueError, RecursionError) as error:
        raise RequestParseError(
            "request must be strict UTF-8 JSON",
            failure_class="io_or_format_error",
        ) from error
    try:
        canonical = rfc8785.dumps(cast(Any, decoded))
    except rfc8785.CanonicalizationError as error:
        raise RequestParseError(
            "request is outside the finite RFC 8785 JSON domain",
            failure_class="io_or_format_error",
        ) from error
    return decoded, canonical


def _require_request_object(
    value: object,
    fields: frozenset[str],
    role: str,
) -> dict[str, object]:
    if type(value) is not dict:
        _request_schema_error(f"{role} must be a JSON object")
    document = cast(dict[str, object], value)
    if frozenset(document) != fields:
        _request_schema_error(f"{role} fields are incomplete or unknown")
    return document


def _request_string(document: dict[str, object], name: str, role: str) -> str:
    value = document[name]
    if type(value) is not str:
        _request_schema_error(f"{role} must be a JSON string")
    return value


def _requested_execution(value: object) -> RequestedExecution:
    document = _require_request_object(
        value,
        _REQUESTED_EXECUTION_FIELDS,
        "requested_execution",
    )
    return RequestedExecution(
        engine_id=_request_string(document, "engine_id", "engine_id"),
        backend_id=_request_string(document, "backend_id", "backend_id"),
        provider_id=_request_string(document, "provider_id", "provider_id"),
        configuration_id=_request_string(document, "configuration_id", "configuration_id"),
        target_id=_request_string(document, "target_id", "target_id"),
        device_id=_request_string(document, "device_id", "device_id"),
        master_dtype=_request_string(document, "master_dtype", "master_dtype"),
        compute_dtype=_request_string(document, "compute_dtype", "compute_dtype"),
        accumulation_dtype=_request_string(
            document,
            "accumulation_dtype",
            "accumulation_dtype",
        ),
        storage_dtype=_request_string(document, "storage_dtype", "storage_dtype"),
        materialization_permission=_request_string(
            document,
            "materialization_permission",
            "materialization_permission",
        ),
    )


def _request_input(value: object) -> RequestArtifactReference:
    document = _require_request_object(value, _REQUEST_INPUT_FIELDS, "input artifact")
    return RequestArtifactReference(
        name=_request_string(document, "name", "input name"),
        contract_id=_request_string(document, "contract_id", "input contract_id"),
        media_type=_request_string(document, "media_type", "input media_type"),
        path=_request_string(document, "path", "input path"),
        byte_count=_request_string(document, "byte_count", "input byte_count"),
        sha256=_request_string(document, "sha256", "input sha256"),
    )


def _request_output(value: object) -> RequestOutputDeclaration:
    document = _require_request_object(value, _REQUEST_OUTPUT_FIELDS, "expected output")
    return RequestOutputDeclaration(
        name=_request_string(document, "name", "output name"),
        contract_id=_request_string(document, "contract_id", "output contract_id"),
        media_type=_request_string(document, "media_type", "output media_type"),
        path=_request_string(document, "path", "output path"),
    )


def _request_array[Item](
    value: object,
    role: str,
    parse_item: Callable[[object], Item],
) -> tuple[Item, ...]:
    if type(value) is not list:
        _request_schema_error(f"{role} must be a JSON array")
    return tuple(parse_item(item) for item in cast(list[object], value))


def parse_request(payload: bytes) -> ParsedRequest:
    """Parse one bounded strict-JSON envelope without performing semantic admission."""

    if type(payload) is not bytes or not 1 <= len(payload) <= _MAXIMUM_REQUEST_BYTE_COUNT:
        _request_format_error("request must be exact nonempty bytes within the 16 MiB bound")
    decoded, canonical = _decode_request_document(payload)
    document = _require_request_object(decoded, _REQUEST_FIELDS, "request")
    allow_substitution = document["allow_substitution"]
    if type(allow_substitution) is not bool:
        _request_schema_error("allow_substitution must be a JSON boolean")
    configuration = document["configuration"]
    return ParsedRequest(
        contract_id=_request_string(document, "contract_id", "contract_id"),
        request_id=_request_string(document, "request_id", "request_id"),
        verb=_request_string(document, "verb", "verb"),
        output_directory=_request_string(document, "output_directory", "output_directory"),
        requested_execution=_requested_execution(document["requested_execution"]),
        allow_substitution=allow_substitution,
        configuration_json=rfc8785.dumps(cast(Any, configuration)),
        configuration_is_object=type(configuration) is dict,
        inputs=_request_array(document["inputs"], "inputs", _request_input),
        expected_outputs=_request_array(
            document["expected_outputs"], "expected_outputs", _request_output
        ),
        canonical_json=canonical,
        request_sha256=hashlib.sha256(canonical).hexdigest(),
    )


__all__ = [
    "ParsedRequest",
    "RequestArtifactReference",
    "RequestOutputDeclaration",
    "RequestParseError",
    "RequestParseFailureClass",
    "RequestedExecution",
    "SelectionJsonFormatError",
    "decode_canonical_selection_json",
    "parse_request",
]


class SelectionJsonFormatError(ValueError):
    """Supplied selection bytes are not strict canonical UTF-8 JSON."""


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    members: dict[str, object] = {}
    for name, value in pairs:
        if name in members:
            raise ValueError(f"selection repeats JSON member {name}")
        members[name] = value
    return members


def _reject_constant(token: str) -> Never:
    raise ValueError(f"selection contains non-finite JSON token {token}")


def decode_canonical_selection_json(payload: bytes) -> object:
    """Decode only byte representation; closed fields and all semantic admission stay local."""
    try:
        document: object = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_members,
            parse_constant=_reject_constant,
        )
        canonical = rfc8785.dumps(cast(Any, document))
    except (UnicodeDecodeError, ValueError, rfc8785.CanonicalizationError) as error:
        raise SelectionJsonFormatError("selection must be strict UTF-8 JSON") from error
    if canonical != payload:
        raise SelectionJsonFormatError("selection bytes are not canonical RFC 8785 JSON")
    return document
