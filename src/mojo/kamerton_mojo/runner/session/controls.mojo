"""Closed ordinary session controls and cumulative completed-work accounting."""

from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.snapshot.snapshot_json import (
    canonical,
    closed,
    field,
    text,
)
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage, _io
from kamerton_mojo.runner.types import EngineRequest, RunnerJsonValue
from kamerton_mojo.runner.forward.forward_sequence_request import (
    MAXIMUM_SEQUENCE_SESSION_COUNT,
)
from kamerton_mojo.runner.train.train_request import (
    has_train_sequence_control,
)

# contract: ordinary non-cyclic session work limit, distinct from the sequence-session ceiling.
comptime MAXIMUM_SESSION_WORK = 4096
# derived: JSON integers remain exact in every protocol consumer's binary64 DTO.
comptime MAXIMUM_SESSION_SEQUENCE = UInt64(9007199254740991)


@fieldwise_init
struct SessionWorkBound(Copyable, Equatable, ImplicitlyCopyable, Movable):
    """Closed session work-limit domain: non-cyclic session vs sequence session."""

    var _value: UInt8
    comptime standard = Self(0)
    comptime extended = Self(1)

    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value

    def maximum(self) -> UInt64:
        if self == Self.extended:
            return UInt64(MAXIMUM_SEQUENCE_SESSION_COUNT)
        return UInt64(MAXIMUM_SESSION_WORK)


@fieldwise_init
struct SessionPrefixPolicy(Copyable, Equatable, ImplicitlyCopyable, Movable):
    """Closed FINISH policy: exact work limit vs positive completed prefix."""

    var _value: UInt8
    comptime exact_limit = Self(0)
    comptime positive_prefix = Self(1)

    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value


@fieldwise_init
struct SessionPolicy(Copyable, ImplicitlyCopyable, Movable):
    """Single resolved session work bound and FINISH prefix policy."""

    var work_bound: SessionWorkBound
    var prefix_policy: SessionPrefixPolicy


def resolve_session_policy(request: EngineRequest) -> SessionPolicy:
    """Resolve work bound and FINISH prefix policy from one session request."""
    var is_cyclic_train = (
        request.verb() == "train" and has_train_sequence_control(request)
    )
    if request.verb() == "forward" or is_cyclic_train:
        return SessionPolicy(
            SessionWorkBound.extended,
            SessionPrefixPolicy.positive_prefix,
        )
    return SessionPolicy(
        SessionWorkBound.standard,
        SessionPrefixPolicy.exact_limit,
    )


def canonical_object(
    bytes: List[UInt8],
) raises OperationFailure -> RunnerJsonValue:
    var value = _json_value(bytes)
    if canonical(value) != bytes:
        raise _io("session_frame_not_canonical")
    # closed() below rejects nonobjects and duplicate/unknown/missing fields.
    return value^


def integer(
    value: RunnerJsonValue,
    maximum: UInt64,
) raises OperationFailure -> UInt64:
    var cursor = _TokenCursor(value.tokens())
    var spelling: String
    try:
        spelling = cursor.take_number()
    except _:
        raise _usage("session_integer_required")
    var result = UInt64(0)
    for byte in spelling.as_bytes():
        if byte < 48 or byte > 57:
            raise _usage("session_integer_required")
        var digit = UInt64(byte - 48)
        if digit > maximum or result > (maximum - digit) // 10:
            raise _usage("session_integer_outside_bounds")
        result = result * 10 + digit
    if not cursor.at_end() or len(spelling.as_bytes()) == 0:
        raise _usage("session_integer_required")
    return result


@fieldwise_init
struct SessionOpen(Movable):
    var request_bytes: List[UInt8]
    var session_id: String
    var work_limit: Int


def parse_open(
    bytes: List[UInt8],
) raises OperationFailure -> SessionOpen:
    var value = canonical_object(bytes)
    try:
        return _decode_open(value, bytes)
    except _:
        raise _usage("session_open_schema_invalid")


def _verify_session_request_slice(
    bytes: List[UInt8],
    request: List[UInt8],
) raises OperationFailure -> List[UInt8]:
    var prefix_text = String('{"kind":"open","request":')
    var prefix = prefix_text.as_bytes()
    if len(bytes) < len(prefix) + len(request):
        raise _io("session_request_slice_missing")
    var retained = List[UInt8]()
    for index in range(len(prefix)):
        if bytes[index] != prefix[index]:
            raise _io("session_open_prefix_differs")
    for index in range(len(request)):
        var byte = bytes[len(prefix) + index]
        if byte != request[index]:
            raise _io("session_request_slice_differs")
        retained.append(byte)
    return retained^


def _decode_open(
    value: RunnerJsonValue,
    bytes: List[UInt8],
) raises OperationFailure -> SessionOpen:
    closed(
        value,
        ["kind", "request", "sequence", "session_id", "session_work_limit"],
    )
    if (
        text(field(value, "kind")) != "open"
        or integer(field(value, "sequence"), MAXIMUM_SESSION_SEQUENCE) != 0
    ):
        raise _usage("session_open_required")
    var nonce = text(field(value, "session_id"))
    if len(nonce.as_bytes()) != 32:
        raise _usage("session_nonce_invalid")
    for byte in nonce.as_bytes():
        if not (byte >= 48 and byte <= 57 or byte >= 97 and byte <= 102):
            raise _usage("session_nonce_invalid")
    var count = integer(
        field(value, "session_work_limit"),
        UInt64(MAXIMUM_SEQUENCE_SESSION_COUNT),
    )
    if count == 0:
        raise _usage("session_work_limit_invalid")
    var request = canonical(field(value, "request"))
    var retained = _verify_session_request_slice(bytes, request)
    return SessionOpen(retained^, nonce, Int(count))


@fieldwise_init
struct SessionCommand(ImplicitlyCopyable):
    var kind: String
    var sequence: UInt64
    var count: Int


def parse_command(
    bytes: List[UInt8],
    work_bound: SessionWorkBound,
) raises OperationFailure -> SessionCommand:
    var value = canonical_object(bytes)
    try:
        return _decode_command(value, work_bound)
    except _:
        raise _usage("session_control_schema_invalid")


def _decode_command(
    value: RunnerJsonValue,
    work_bound: SessionWorkBound,
) raises OperationFailure -> SessionCommand:
    var kind = text(field(value, "kind"))
    var sequence = integer(field(value, "sequence"), MAXIMUM_SESSION_SEQUENCE)
    if sequence == 0:
        raise _usage("session_sequence_must_be_positive")
    var count = 0
    if kind == "run":
        closed(value, ["kind", "sequence", "work_count"])
        count = Int(
            integer(
                field(value, "work_count"),
                work_bound.maximum(),
            )
        )
        if count == 0:
            raise _usage("session_work_must_be_positive")
    elif kind == "empty" or kind == "finish":
        closed(value, ["kind", "sequence"])
    else:
        raise _usage("session_control_unknown")
    return SessionCommand(kind, sequence, count)


struct SessionState(Movable):
    var _nonce: String
    var _limit: Int
    var _sequence: UInt64
    var _completed: Int
    var _outstanding: Int
    var _terminal: Bool
    var _prefix_policy: SessionPrefixPolicy

    def __init__(
        out self,
        opening: SessionOpen,
        prefix_policy: SessionPrefixPolicy,
    ):
        self._nonce = opening.session_id
        self._limit = opening.work_limit
        self._sequence = 0
        self._completed = 0
        self._outstanding = 0
        self._terminal = False
        self._prefix_policy = prefix_policy

    def accept(mut self, command: SessionCommand) raises OperationFailure:
        if (
            self._terminal
            or self._outstanding != 0
            or self._sequence == MAXIMUM_SESSION_SEQUENCE
            or command.sequence != self._sequence + 1
        ):
            raise _usage("session_order_or_failed_prefix")
        if command.kind == "run":
            if (
                command.count < 1
                or command.count > self._limit - self._completed
            ):
                # Failed RUN admission closes this session without advancing
                # any engine work, completion count or accepted sequence.
                if self._prefix_policy == SessionPrefixPolicy.positive_prefix:
                    self._terminal = True
                raise _usage("session_work_exceeds_allowance")
            self._outstanding = command.count
        elif command.kind == "finish":
            if self._prefix_policy == SessionPrefixPolicy.positive_prefix:
                if self._completed < 1 or self._completed > self._limit:
                    raise _usage("session_finish_requires_positive_work")
            elif self._completed != self._limit:
                raise _usage("session_finish_requires_complete_work")
            self._terminal = True
        self._sequence = command.sequence

    def response(
        self, kind: String, extra: String = ""
    ) raises OperationFailure -> List[UInt8]:
        var bytes = List[UInt8]()
        _append_ascii(bytes, '{"kind":')
        _append_json_string(bytes, kind)
        _append_ascii(
            bytes, ',"sequence":' + String(self._sequence) + ',"session_id":'
        )
        _append_json_string(bytes, self._nonce)
        _append_ascii(bytes, extra + "}")
        return canonical(_json_value(bytes))

    def completed(
        mut self, actual: UInt64
    ) raises OperationFailure -> List[UInt8]:
        if self._outstanding < 1 or actual != UInt64(
            self._completed + self._outstanding
        ):
            raise _io("session_actual_completion_differs")
        var count = self._outstanding
        self._completed += count
        self._outstanding = 0
        return self.response(
            "completed",
            ',"completed_work":'
            + String(count)
            + ',"completed_total_work":'
            + String(actual),
        )
