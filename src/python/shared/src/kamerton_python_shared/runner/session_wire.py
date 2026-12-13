"""Closed ordinary-session frames, retaining the request bytes received on the wire."""

import json
import re
from dataclasses import dataclass
from typing import BinaryIO, cast

import rfc8785

# Contract: the ordinary request byte ceiling and exact JSON integer domain.
MAXIMUM_FRAME_BYTES = 16 * 1024 * 1024
MAXIMUM_SEQUENCE = (1 << 53) - 1
_OPEN_PREFIX = b'{"kind":"open","request":'
_SESSION_ID = re.compile(r"[0-9a-f]{32}\Z", re.ASCII)
type _JsonValue = bool | int | float | str | tuple[_JsonValue, ...] | dict[str, _JsonValue] | None


def _json_value(value: object) -> _JsonValue:
    """Narrow supported RFC 8785 values without weakening its numeric/string validation."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_json_value(item) for item in value)
    if isinstance(value, dict):
        document: dict[str, _JsonValue] = {}
        for name, item in value.items():
            if not isinstance(name, str):
                raise rfc8785.CanonicalizationError("session JSON object keys must be strings")
            document[name] = _json_value(item)
        return document
    raise rfc8785.CanonicalizationError("session response contains an unsupported JSON value")


class SessionError(ValueError):
    """Pre-report ordinary process taxonomy: invalid controls 2; failed transport 4."""

    def __init__(self, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def bounded_integer(value: object, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise SessionError("session integer is outside its admitted bounds")
    return value


def _object(payload: bytes) -> dict[str, object]:
    try:
        value: object = json.loads(payload)
        if type(value) is not dict or rfc8785.dumps(value) != payload:
            raise SessionError("session frame requires a canonical JSON object", 4)
    except (ValueError, UnicodeError, rfc8785.CanonicalizationError) as error:
        raise SessionError("session frame requires canonical UTF-8 JSON", 4) from error
    return cast(dict[str, object], value)


def _read_exact(stream: BinaryIO, count: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < count:
        chunk = stream.read(count - len(chunks))
        if not chunk:
            raise SessionError("ordinary session frame is truncated", 4)
        chunks.extend(chunk)
    return bytes(chunks)


def read_frame(stream: BinaryIO) -> bytes:
    try:
        count = int.from_bytes(_read_exact(stream, 4), "big")
        if not 1 <= count <= MAXIMUM_FRAME_BYTES:
            raise SessionError("ordinary session frame exceeds its byte bound", 4)
        return _read_exact(stream, count)
    except OSError as error:
        raise SessionError("ordinary session frame read failed", 4) from error


def write_frame(stream: BinaryIO, value: dict[str, object]) -> None:
    try:
        payload = rfc8785.dumps(_json_value(value))
        if not 1 <= len(payload) <= MAXIMUM_FRAME_BYTES:
            raise SessionError("ordinary session response exceeds its byte bound", 4)
        frame = len(payload).to_bytes(4, "big") + payload
        offset = 0
        while offset < len(frame):
            count = stream.write(frame[offset:])
            if count is None or count <= 0:
                raise SessionError("ordinary session frame write is incomplete", 4)
            offset += count
        stream.flush()
    except (OSError, rfc8785.CanonicalizationError) as error:
        raise SessionError("ordinary session response write failed", 4) from error


@dataclass(frozen=True, slots=True)
class SessionOpen:
    request_bytes: bytes
    session_id: str
    work_limit: int

    @classmethod
    def parse(cls, payload: bytes) -> SessionOpen:
        document = _object(payload)
        if (
            set(document) != {"kind", "request", "sequence", "session_id", "session_work_limit"}
            or document["kind"] != "open"
            or bounded_integer(document["sequence"], 0, 0) != 0
            or type(document["request"]) is not dict
        ):
            raise SessionError("first session frame must be sequence-zero OPEN")
        session_id = document["session_id"]
        if type(session_id) is not str or _SESSION_ID.fullmatch(session_id) is None:
            raise SessionError("OPEN requires its fresh128-bit nonce")
        work_limit = bounded_integer(document["session_work_limit"], 1, MAXIMUM_SEQUENCE)
        if not payload.startswith(_OPEN_PREFIX):
            raise SessionError("OPEN field order differs")
        decoded = payload.decode("utf-8")
        _, end = json.JSONDecoder().raw_decode(decoded, len(_OPEN_PREFIX))
        # Hash/authenticate the exact received slice, never a reconstructed request.
        request = decoded[len(_OPEN_PREFIX) : end].encode("utf-8")
        return cls(request, session_id, work_limit)


@dataclass(frozen=True, slots=True)
class SessionCommand:
    kind: str
    sequence: int
    count: int = 0

    @classmethod
    def parse(cls, payload: bytes) -> SessionCommand:
        document = _object(payload)
        kind = document.get("kind")
        fields = {"kind", "sequence", "work_count"} if kind == "run" else {"kind", "sequence"}
        if (
            not isinstance(kind, str)
            or kind not in ("empty", "run", "finish")
            or set(document) != fields
        ):
            raise SessionError("unknown or malformed ordinary session control")
        sequence = bounded_integer(document["sequence"], 1, MAXIMUM_SEQUENCE)
        count = bounded_integer(document["work_count"], 1, MAXIMUM_SEQUENCE) if kind == "run" else 0
        return cls(kind, sequence, count)
