"""One portable length-prefixed ordinary-session wire, without engine timing or maths."""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass
from typing import ClassVar

from ..adaptive.adaptive_parameters import MAXIMUM_ORDINARY_TRAIN_STEPS
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    parse_json_bytes,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    sha256_bytes,
)
from ..measurement.measurement_inference_inputs import (
    MAXIMUM_FORWARD_COUNT,
    MAXIMUM_SESSION_FORWARD_COUNT,
)
from ..time_budget.train_sequence_inputs import (
    MAXIMUM_SESSION_TRAIN_STEPS,
    TRAIN_SEQUENCE_CONTROL_ROLE,
)

LENGTH_BYTES = 4
MAXIMUM_SEQUENCE = (1 << 53) - 1
_SESSION_ID = re.compile(r"[0-9a-f]{32}\Z", re.ASCII)
_OPEN_PREFIX = b'{"kind":"open","request":'


def fresh_session_id() -> str:
    """A fresh harness128-bit nonce, never a content-derived engine identity."""
    return secrets.token_hex(16)


def encode_frame(body: bytes) -> bytes:
    if type(body) is not bytes or not 1 <= len(body) <= MAXIMUM_JSON_BYTES:
        raise BenchmarkError(
            "BENCH_SESSION_FRAME", "session frame length is outside the ordinary cap"
        )
    return len(body).to_bytes(LENGTH_BYTES, "big") + body


def decode_body(body: bytes) -> JsonObject:
    frame = parse_json_bytes(body, "ordinary session frame")
    if canonical_json_bytes(frame) != body:
        raise BenchmarkError("BENCH_SESSION_FRAME", "session frame must be canonical UTF-8 JSON")
    return frame


def verify_finished_report(ack: JsonObject, report_bytes: bytes) -> None:
    """Bind the ordinary report to the destination, length and hash acknowledged by FINISH."""
    reference = require_object(ack["report"], "final report")
    if reference["path"] != "outputs/report.json":
        raise BenchmarkError(
            "BENCH_SESSION_REPORT", "FINISH report differs from ordinary destination"
        )
    if reference["byte_count"] != str(len(report_bytes)) or reference["sha256"] != sha256_bytes(
        report_bytes
    ):
        raise BenchmarkError(
            "BENCH_SESSION_REPORT", "FINISH report bytes differ from ordinary report"
        )


class FrameReader:
    """Bounded partial-read state, never scanning past unframed bytes."""

    def __init__(self) -> None:
        self._pending = bytearray()
        self._length: int | None = None

    def feed(self, chunk: bytes) -> list[bytes]:
        if len(chunk) > MAXIMUM_JSON_BYTES + LENGTH_BYTES:
            raise BenchmarkError("BENCH_SESSION_FRAME", "incoming frame chunk exceeds byte budget")
        self._pending.extend(chunk)
        frames = []
        while True:
            if self._length is None:
                if len(self._pending) < LENGTH_BYTES:
                    break
                self._length = int.from_bytes(self._pending[:LENGTH_BYTES], "big")
                del self._pending[:LENGTH_BYTES]
                if not 1 <= self._length <= MAXIMUM_JSON_BYTES:
                    raise BenchmarkError(
                        "BENCH_SESSION_FRAME", "unframed or oversized engine output"
                    )
            if len(self._pending) < self._length:
                break
            frames.append(bytes(self._pending[: self._length]))
            del self._pending[: self._length]
            self._length = None
        return frames

    def require_boundary(self) -> None:
        if self._pending or self._length is not None:
            raise BenchmarkError("BENCH_SESSION_FRAME", "trailing/truncated session frame")


def open_body(raw_request: bytes, session_id: str, work_limit: int) -> bytes:
    """Embed the original request slice verbatim; do not hash a parsed/reserialized copy."""
    if _SESSION_ID.fullmatch(session_id) is None:
        raise BenchmarkError("BENCH_SESSION_ID", "fresh128-bit harness nonce is required")
    require_integer(work_limit, 1, MAXIMUM_SEQUENCE, "session work limit")
    # Validate separately without changing the exact bytes embedded or hashed.
    parse_json_bytes(raw_request, "ordinary session request")
    body = (
        _OPEN_PREFIX
        + raw_request
        + b',"sequence":0,"session_id":'
        + canonical_json_bytes(session_id)
        + b',"session_work_limit":'
        + str(work_limit).encode("ascii")
        + b"}"
    )
    decode_body(body)
    return body


def received_open_request(body: bytes) -> tuple[JsonObject, bytes]:
    """Engine-side shared framing control preserves the actual received request bytes."""
    frame = decode_body(body)
    require_exact_fields(
        frame,
        frozenset({"kind", "request", "sequence", "session_id", "session_work_limit"}),
        "session OPEN",
    )
    if frame["kind"] != "open" or type(frame["sequence"]) is not int or frame["sequence"] != 0:
        raise BenchmarkError("BENCH_SESSION_OPEN", "first frame must be sequence-zero OPEN")
    session_id = frame["session_id"]
    if type(session_id) is not str or _SESSION_ID.fullmatch(session_id) is None:
        raise BenchmarkError("BENCH_SESSION_ID", "OPEN nonce is invalid")
    require_integer(frame["session_work_limit"], 1, MAXIMUM_SEQUENCE, "OPEN work limit")
    require_object(frame["request"], "ordinary OPEN request")
    if not body.startswith(_OPEN_PREFIX):
        raise BenchmarkError("BENCH_SESSION_OPEN", "OPEN framing order differs")
    decoded = body.decode("utf-8")
    start = len(_OPEN_PREFIX)
    _request, end = json.JSONDecoder().raw_decode(decoded, start)
    return frame, decoded[start:end].encode("utf-8")


@dataclass
class SessionState:
    """One outstanding command; terminal failures cannot reclaim work or retry a nonce."""

    session_id: str
    request_sha256: str
    source_binding: JsonObject
    work_limit: int
    sequence: int = 0
    completed_work: int = 0
    attempted_work: int = 0
    outstanding: JsonObject | None = None
    finished: bool = False
    ready: bool = False
    # Time-budget forward and cyclic train sessions declare a maximum and FINISH their actual
    # positive prefix; every other session keeps the exact-prefix rule.
    positive_prefix: bool = False
    _READY_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "kind",
            "sequence",
            "session_id",
            "initial_request_sha256",
            "source_binding",
            "session_work_limit",
        }
    )

    @classmethod
    def for_request(
        cls,
        request: bytes,
        session_id: str,
        source_binding: JsonObject,
        work_limit: int,
        *,
        positive_prefix: bool = False,
    ) -> SessionState:
        document = parse_json_bytes(request, "ordinary session request")
        operation = document.get("verb")
        if operation not in {"train", "forward"}:
            raise BenchmarkError("BENCH_SESSION_OPERATION", "only ordinary train/forward sessions")
        if operation == "train" and positive_prefix:
            inputs = document.get("inputs")
            if not isinstance(inputs, list) or not any(
                isinstance(item, dict) and item.get("name") == TRAIN_SEQUENCE_CONTROL_ROLE
                for item in inputs
            ):
                raise BenchmarkError(
                    "BENCH_SESSION_OPERATION",
                    "positive-prefix train session requires train_sequence_control",
                )
        maximum = (
            MAXIMUM_SESSION_TRAIN_STEPS
            if operation == "train" and positive_prefix
            else MAXIMUM_ORDINARY_TRAIN_STEPS
            if operation == "train"
            else MAXIMUM_SESSION_FORWARD_COUNT
            if positive_prefix
            else MAXIMUM_FORWARD_COUNT
        )
        require_integer(work_limit, 1, maximum, "cumulative ordinary session work limit")
        open_body(request, session_id, work_limit)
        return cls(
            session_id,
            sha256_bytes(request),
            source_binding,
            work_limit,
            positive_prefix=positive_prefix,
        )

    @property
    def forward_maximum(self) -> int:
        return MAXIMUM_SESSION_FORWARD_COUNT if self.positive_prefix else MAXIMUM_FORWARD_COUNT

    def accept_ready(self, frame: JsonObject) -> None:
        if self.ready or self.finished:
            raise BenchmarkError("BENCH_SESSION_ORDER", "READY repeated after session admission")
        require_exact_fields(frame, self._READY_FIELDS, "session READY")
        require_integer(frame["session_work_limit"], 1, self.work_limit, "READY work limit")
        if (
            frame["kind"] != "ready"
            or type(frame["sequence"]) is not int
            or frame["sequence"] != 0
            or frame["session_id"] != self.session_id
            or frame["initial_request_sha256"] != self.request_sha256
            or frame["source_binding"] != self.source_binding
            or frame["session_work_limit"] != self.work_limit
        ):
            raise BenchmarkError(
                "BENCH_SESSION_BINDING", "READY differs from nonce/request/source/work"
            )

        self.ready = True

    def command(self, kind: str, count: int | None = None) -> bytes:
        if not self.ready or self.finished or self.outstanding is not None:
            raise BenchmarkError(
                "BENCH_SESSION_ORDER", "session is terminal or has outstanding work"
            )
        if kind not in {"empty", "run", "finish"}:
            raise BenchmarkError("BENCH_SESSION_ORDER", "unknown ordinary session command")
        if kind == "finish" and not self.positive_prefix and self.completed_work != self.work_limit:
            raise BenchmarkError("BENCH_SESSION_WORK", "FINISH requires the complete OPEN prefix")
        if kind == "finish" and self.positive_prefix and self.completed_work < 1:
            raise BenchmarkError(
                "BENCH_SESSION_WORK", "FINISH requires a positive completed prefix"
            )
        self.sequence = require_integer(self.sequence + 1, 1, MAXIMUM_SEQUENCE, "session sequence")
        frame: JsonObject = {"kind": kind, "sequence": self.sequence}
        if kind == "run":
            count = require_integer(count, 1, self.work_limit - self.attempted_work, "RUN work")
            self.attempted_work += count
            frame["work_count"] = count
        elif count is not None:
            raise BenchmarkError("BENCH_SESSION_WORK", "only RUN carries a work count")
        self.outstanding = frame
        return encode_frame(canonical_json_bytes(frame))

    def acknowledge(self, frame: JsonObject) -> None:
        pending = require_object(self.outstanding, "outstanding session command")
        kind = pending["kind"]
        expected = "completed" if kind == "run" else "finished" if kind == "finish" else "empty"
        fields = {"kind", "sequence", "session_id"}
        if kind == "run":
            fields |= {"completed_work", "completed_total_work"}
        elif kind == "finish":
            fields |= {"report", "completed_total_work"}
        require_exact_fields(frame, frozenset(fields), "session acknowledgement")
        if (
            frame["kind"] != expected
            or type(frame["sequence"]) is not int
            or frame["sequence"] != self.sequence
            or frame["session_id"] != self.session_id
        ):
            raise BenchmarkError("BENCH_SESSION_ORDER", "acknowledgement identity/order differs")
        if kind == "run":
            count = pending["work_count"]
            require_integer(frame["completed_work"], 1, self.work_limit, "completed work")
            require_integer(
                frame["completed_total_work"], 1, self.work_limit, "completed total work"
            )
            if (
                frame["completed_work"] != count
                or frame["completed_total_work"] != self.attempted_work
            ):
                raise BenchmarkError("BENCH_SESSION_WORK", "acknowledgement completed work differs")
            self.completed_work = self.attempted_work
        elif kind == "finish":
            require_integer(
                frame["completed_total_work"], 0, self.work_limit, "terminal total work"
            )
            if frame["completed_total_work"] != self.completed_work:
                raise BenchmarkError("BENCH_SESSION_WORK", "terminal work count differs")
            report = require_object(frame["report"], "ordinary final report reference")
            require_exact_fields(
                report,
                frozenset({"name", "contract_id", "media_type", "path", "byte_count", "sha256"}),
                "ordinary final report reference",
            )
            require_sha256(
                report["sha256"], "ordinary final report", error_code="BENCH_SESSION_REPORT"
            )
            self.finished = True
        self.outstanding = None
