"""Backend-free ordinary forward sequence roles and canonical count control."""

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Self

import rfc8785
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)

from ..runner.artifact_formats import PROTOCOL_FORMAT

__all__ = [
    "FORWARD_CONTROL_ROLE",
    "FORWARD_CONTROL_SCHEMA",
    "MAXIMUM_FORWARD_COUNT",
    "MAXIMUM_FORWARD_INPUTS",
    "MAXIMUM_SESSION_FORWARD_COUNT",
    "ForwardExecutionCallbacks",
    "PreparedForwardRanges",
    "PreparedOperationContext",
    "execute_completed_forwards",
    "execute_forward_range",
    "execute_training_range",
    "forward_sequence_sources",
    "normalized_forward_sequence_request",
    "parse_canonical_sequence_count",
    "parse_forward_count",
]
FORWARD_CONTROL_ROLE = "forward_sequence_control"
FORWARD_CONTROL_SCHEMA = "kamerton.forward-sequence-control/v1"
# The limit permits at most 4096 completed forwards; K retains the existing
# conservative training-derived file allowance (six shared, two per step).
# The 4096 denominator is MEAS's retained-file limit, not a tensor/byte ceiling.
MAXIMUM_FORWARD_COUNT = 4096
MAXIMUM_SESSION_FORWARD_COUNT = 2_147_483_647
MAXIMUM_FORWARD_INPUTS = (4096 - 6) // 2
_STEP_ROLE = re.compile(r"step_([0-9]{8})_input\Z", re.ASCII)


def normalized_forward_sequence_request(
    request: ParsedRequest, sources: tuple[RequestArtifactReference, ...]
) -> ParsedRequest:
    """Reuse the ordinary single-input authenticator without changing the outer request."""
    shared = tuple(
        source
        for source in request.inputs
        if source.name in {"parameters", "parameter_state_report", "last_reset_event"}
    )
    return replace(request, inputs=(*shared, replace(sources[0], name="input")))


def execute_completed_forwards[Input, Output](
    inputs: tuple[Input, ...],
    count: int,
    predict: Callable[[Input, int], Output],
    completed_count: Callable[[], int],
) -> Output:
    """Cycle inputs and verify the owner's post-device-work completion witness.

    The owners advance this counter only after output/status synchronization.
    Fresh Python wrappers are not a work, storage-freshness or numerical witness;
    owner/adapter tests independently compare the per-input outputs and storage.
    """
    if type(count) is not int or not 1 <= len(inputs) <= count <= MAXIMUM_FORWARD_COUNT:
        raise ValueError("forward execution requires integer K <= N <= 4096")
    return execute_forward_range(inputs, 0, count, predict, completed_count)


def execute_forward_range[Input, Output](
    inputs: tuple[Input, ...],
    start: int,
    count: int,
    predict: Callable[[Input, int], Output],
    completed_count: Callable[[], int],
) -> Output:
    """Complete one positive range of an input cycle with absolute completion witnesses."""
    if (
        type(start) is not int
        or type(count) is not int
        or not inputs
        or start < 0
        or count < 1
        or start + count > MAXIMUM_FORWARD_COUNT
    ):
        raise ValueError(
            "forward range requires nonempty inputs and integer 0 <= start < end <= 4096"
        )
    return _execute_forward_ordinals(inputs, range(start, start + count), predict, completed_count)


def _execute_forward_ordinals[Input, Output](
    inputs: tuple[Input, ...],
    ordinals: range,
    predict: Callable[[Input, int], Output],
    completed_count: Callable[[], int],
) -> Output:
    """Execute the owner's already-admitted absolute range and join each completion witness."""
    result = None
    for ordinal in ordinals:
        output = predict(inputs[ordinal % len(inputs)], ordinal)
        completed = completed_count()
        if type(completed) is not int or completed != ordinal + 1:
            raise RuntimeError("resident forward completion count differs from ordered work")
        result = output
    if result is None:
        raise RuntimeError("resident forward completed without an output")
    return result


class PreparedOperationContext(ABC):
    """Fieldless context lifetime; each native owner keeps its own guard and release policy."""

    __slots__ = ()

    @abstractmethod
    def _require_active(self) -> object: ...

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> Self:
        self._require_active()
        return self

    def __exit__(
        self,
        _error_type: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()


def execute_training_range(
    start: int,
    count: int,
    limit: int,
    advance: Callable[[int], None],
    close: Callable[[], None],
) -> None:
    """Advance an admitted absolute batch range; release the same owner on failed work."""
    if type(count) is not int or not 1 <= count <= limit - start:
        raise ValueError("training range must fit the remaining admitted batches")
    try:
        for ordinal in range(start, start + count):
            advance(ordinal)
    except BaseException:
        close()
        raise


@dataclass(frozen=True, slots=True)
class ForwardExecutionCallbacks[Input, Output]:
    """One loaded native owner's prediction, synchronized completion witness and release."""

    predict: Callable[[Input, int], Output]
    completed_count: Callable[[], int]
    release: Callable[[], None]


class PreparedForwardRanges[Input, Output](PreparedOperationContext):
    """Backend-free loaded lifetime and absolute input cursor through native callbacks."""

    def __init__(
        self,
        inputs: tuple[Input, ...],
        count: int,
        execution: ForwardExecutionCallbacks[Input, Output],
        *,
        session: bool = False,
    ) -> None:
        maximum = MAXIMUM_SESSION_FORWARD_COUNT if session else MAXIMUM_FORWARD_COUNT
        if type(count) is not int or not 1 <= len(inputs) <= count <= maximum:
            execution.release()
            raise ValueError(f"forward execution requires integer K <= N <= {maximum}")
        self._session = session
        self._inputs = inputs
        self._work_limit = count
        self._execution: ForwardExecutionCallbacks[Input, Output] | None = execution
        self._completed = 0
        self._result: Output | None = None
        self._closed = False
        self._finished = False

    @property
    def work_limit(self) -> int:
        return self._work_limit

    @property
    def completed_work(self) -> int:
        return self._completed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            execution, self._execution = self._execution, None
            self._inputs = ()
            self._result = None
            if execution is not None:
                execution.release()

    def _require_active(self) -> None:
        if self._closed or self._finished:
            raise RuntimeError("prepared forward sequence is closed or finalized")

    def run(self, count: int) -> None:
        self._require_active()
        if type(count) is not int or not 1 <= count <= self.work_limit - self._completed:
            raise ValueError("forward range must fit the remaining authenticated count")
        execution = self._execution
        assert execution is not None
        try:
            self._result = _execute_forward_ordinals(
                self._inputs,
                range(self._completed, self._completed + count),
                execution.predict,
                execution.completed_count,
            )
            self._completed += count
        except BaseException:
            self.close()
            raise

    def finish(self) -> Output:
        return self._finish(self.work_limit)

    def finish_session(self) -> Output:
        """Capture a positive actual prefix only for an explicitly prepared forward session."""
        self._require_active()
        if not self._session:
            raise ValueError("partial forward result requires an admitted session")
        return self._finish(1)

    def _finish(self, minimum: int) -> Output:
        self._require_active()
        if not minimum <= self._completed <= self.work_limit or self._result is None:
            raise ValueError("forward result requires its complete authenticated count")
        self._finished = True
        return self._result


def forward_sequence_sources(request: ParsedRequest) -> tuple[RequestArtifactReference, ...]:
    """Validate K distinct, contiguous input identities without reading their bytes."""
    names = tuple(reference.name for reference in request.inputs)
    outputs = tuple(reference.name for reference in request.expected_outputs)
    if len(set(names)) != len(names) or len(set(outputs)) != len(outputs):
        raise ValueError("forward sequence artifact roles must be unique")
    optional = {"parameter_state_report", "last_reset_event"} & set(names)
    if "last_reset_event" in optional and "parameter_state_report" not in optional:
        raise ValueError("last_reset_event requires parameter_state_report")
    ordered = set(names) - {"parameters", FORWARD_CONTROL_ROLE} - optional
    if "parameters" not in names or FORWARD_CONTROL_ROLE not in names or not ordered:
        raise ValueError("forward sequence requires parameters, control and ordered inputs")
    if len(ordered) > MAXIMUM_FORWARD_INPUTS:
        raise ValueError("forward distinct input-file resource bound exceeded")
    if any(_STEP_ROLE.fullmatch(name) is None for name in ordered):
        raise ValueError("forward step roles must be exact eight-digit input roles")
    if ordered != {f"step_{ordinal:08d}_input" for ordinal in range(len(ordered))}:
        raise ValueError("forward input ordinals must be contiguous from zero")
    references = {reference.name: reference for reference in request.inputs}
    control = references[FORWARD_CONTROL_ROLE]
    if (control.contract_id, control.media_type) != PROTOCOL_FORMAT:
        raise ValueError("forward sequence control requires the protocol JSON identity")
    result = tuple(references[f"step_{ordinal:08d}_input"] for ordinal in range(len(ordered)))
    if len({(source.byte_count, source.sha256) for source in result}) != len(result):
        raise ValueError("forward sequence inputs must have distinct artifact identities")
    return result


def parse_canonical_sequence_count(
    payload: bytes,
    *,
    schema: str,
    count_field: str,
    bounds: tuple[int, int],
    error_message: str,
) -> int:
    """Admit one closed two-field canonical sequence-control count after authentication."""
    minimum, maximum = bounds
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError(error_message) from error
    if type(document) is not dict or set(document) != {"schema", count_field}:
        raise ValueError(error_message)
    count = document[count_field]
    if (
        document["schema"] != schema
        or type(count) is not int
        or not 1 <= minimum <= count <= maximum
        or rfc8785.dumps(document) != payload
    ):
        raise ValueError(error_message)
    return count


def parse_forward_count(payload: bytes, length: int, *, session: bool = False) -> int:
    """Admit the exact canonical control only after caller-owned authentication."""
    maximum = MAXIMUM_SESSION_FORWARD_COUNT if session else MAXIMUM_FORWARD_COUNT
    return parse_canonical_sequence_count(
        payload,
        schema=FORWARD_CONTROL_SCHEMA,
        count_field="forward_count",
        bounds=(length, maximum),
        error_message=f"forward control requires its schema and integer K <= N <= {maximum}",
    )
