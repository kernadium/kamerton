"""One session's protocol evidence: three append-only byte streams and one exchange index.

Every byte the harness wrote to the engine's stdin, read from its stdout and read from its stderr
is appended, in exchange order, to one stream file per channel. After each completed exchange one
canonical JSON line is appended to the index: the exchange's sequence, the offset, length and
SHA-256 of its slice of each stream, and its response record. Binary never enters JSON.

The file count is fixed per session, whatever the exchange count. Each file is created once
(``O_EXCL``), only appended while its session runs and closed at the end, never rewritten. The
streams are made durable before the index line that points into them, so a session that dies
mid-way leaves an index whose complete lines verify; only a torn final line and stream bytes
past the last complete exchange can remain, and a sealed (finished) session admits neither.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    parse_json_bytes,
    read_regular_file,
    require_exact_fields,
    require_integer,
    require_object,
    sha256_bytes,
)

SENT_STREAM = "session-sent.bin"
RECEIVED_STREAM = "session-received.bin"
STDERR_STREAM = "session-stderr.bin"
EXCHANGE_INDEX = "session-exchanges.jsonl"
_STREAMS = {"sent": SENT_STREAM, "received": RECEIVED_STREAM, "stderr": STDERR_STREAM}
# Derived: the three streams plus the index, independent of the number of exchanges.
SESSION_EVIDENCE_FILES = len(_STREAMS) + 1
_ENTRY_FIELDS = frozenset({"sequence", "record", *_STREAMS})
_SLICE_FIELDS = frozenset({"offset", "byte_count", "sha256"})
_LARGEST = (1 << 63) - 1


@dataclass(frozen=True, slots=True)
class ExchangeBytes:
    """Exactly what one exchange wrote to stdin and read from stdout and stderr."""

    sent: bytes
    received: bytes
    stderr: bytes


@dataclass(frozen=True, slots=True)
class RetainedExchange:
    """One verified exchange: its authenticated stream slices and its response record."""

    channels: ExchangeBytes
    record: JsonObject


def stderr_reference(errors: bytes) -> JsonObject:
    """The response record's stderr: this exchange's slice of the session's stderr stream."""
    return {"path": STDERR_STREAM, "byte_count": len(errors), "sha256": sha256_bytes(errors)}


def _append(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        view = view[os.write(descriptor, view) :]
    os.fsync(descriptor)


class SessionEvidenceWriter:
    """The single writer of one session's evidence files, opened at its first exchange."""

    def __init__(self, directory_fd: int) -> None:
        self._directory = directory_fd
        self._descriptors: dict[str, int] = {}
        self._offsets = dict.fromkeys(_STREAMS, 0)
        self._sequence = 0
        self._closed = False

    def _open(self) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_CLOEXEC | os.O_NOFOLLOW
        try:
            for channel, name in (*_STREAMS.items(), ("index", EXCHANGE_INDEX)):
                self._descriptors[channel] = os.open(name, flags, 0o600, dir_fd=self._directory)
            os.fsync(self._directory)
        except OSError as caught_error:
            raise BenchmarkError(
                "BENCH_FILE_CREATE", "cannot create session evidence streams"
            ) from caught_error

    def append(self, exchange: ExchangeBytes, record: JsonObject) -> None:
        """Append the slices, make them durable, then append the index line naming them."""
        if self._closed:
            raise BenchmarkError("BENCH_SESSION_ORDER", "session evidence already sealed")
        if not self._descriptors:
            self._open()
        entry: JsonObject = {"sequence": self._sequence, "record": record}
        payloads = (exchange.sent, exchange.received, exchange.stderr)
        try:
            for channel, payload in zip(_STREAMS, payloads, strict=True):
                entry[channel] = {
                    "offset": self._offsets[channel],
                    "byte_count": len(payload),
                    "sha256": sha256_bytes(payload),
                }
                _append(self._descriptors[channel], payload)
                self._offsets[channel] += len(payload)
            _append(self._descriptors["index"], canonical_json_bytes(entry) + b"\n")
        except OSError as caught_error:
            raise BenchmarkError(
                "BENCH_FILE_CREATE", "cannot append session evidence"
            ) from caught_error
        self._sequence += 1

    def close(self) -> None:
        """Seal: no later append; every descriptor is closed exactly once."""
        self._closed = True
        descriptors, self._descriptors = self._descriptors, {}
        for descriptor in descriptors.values():
            os.close(descriptor)


def _refuse(message: str) -> BenchmarkError:
    return BenchmarkError("BENCH_SESSION_REPLAY", message)


def _slice(stream: bytes, value: JsonValue, offset: int) -> bytes:
    reference = require_object(value, "stream slice")
    require_exact_fields(reference, _SLICE_FIELDS, "stream slice")
    count = require_integer(reference["byte_count"], 0, _LARGEST, "slice byte count")
    if reference["offset"] != offset:
        raise _refuse("session stream slice is out of exchange order")
    if offset + count > len(stream):
        raise _refuse("session stream index points past the end of its stream")
    payload = stream[offset : offset + count]
    if reference["sha256"] != sha256_bytes(payload):
        raise _refuse("session stream slice digest differs")
    return payload


def _entry(line: bytes, sequence: int) -> JsonObject:
    entry = parse_json_bytes(line, "session exchange index line")
    if canonical_json_bytes(entry) != line:
        raise _refuse("session exchange index line is not canonical JSON")
    require_exact_fields(entry, _ENTRY_FIELDS, "session exchange index line")
    if entry["sequence"] != sequence:
        raise _refuse("session exchange index is out of exchange order")
    return entry


def read_session_evidence(directory: Path, *, sealed: bool = True) -> list[RetainedExchange]:
    """Every complete indexed exchange, each slice authenticated in order.

    A sealed session must end exactly at its last exchange. Unsealed evidence (a session that died
    mid-way) may end in a torn index line and stream bytes no complete line names; the verified
    prefix is returned and nothing past it is trusted.
    """
    streams = {channel: read_regular_file(directory / name) for channel, name in _STREAMS.items()}
    lines = read_regular_file(directory / EXCHANGE_INDEX).split(b"\n")
    if lines.pop() and sealed:
        raise _refuse("sealed session exchange index ends in a torn line")
    offsets = dict.fromkeys(_STREAMS, 0)
    exchanges: list[RetainedExchange] = []
    for sequence, line in enumerate(lines):
        entry = _entry(line, sequence)
        sent, received, errors = (
            _slice(streams[channel], entry[channel], offsets[channel]) for channel in _STREAMS
        )
        for channel, payload in zip(_STREAMS, (sent, received, errors), strict=True):
            offsets[channel] += len(payload)
        record = require_object(entry["record"], "retained exchange record")
        if record.get("stderr") != stderr_reference(errors):
            raise _refuse("exchange record stderr differs from its stream slice")
        exchanges.append(RetainedExchange(ExchangeBytes(sent, received, errors), record))
    if sealed and any(len(streams[channel]) != offsets[channel] for channel in _STREAMS):
        raise _refuse("sealed session stream extends past its last indexed exchange")
    return exchanges


def first_indexed_record(index: bytes) -> JsonObject:
    """The READY record from the index's first complete line (its slices verified elsewhere)."""
    line, separator, _rest = index.partition(b"\n")
    if not separator:
        raise _refuse("session exchange index has no complete line")
    return require_object(_entry(line, 0)["record"], "READY record")
