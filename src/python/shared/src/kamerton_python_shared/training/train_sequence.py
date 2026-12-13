"""Backend-free ordinary train sequence roles, cyclic control parsing, cursor and step records."""

import re
from abc import abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.graph.forward_sequence import (
    PreparedOperationContext,
    execute_training_range,
    parse_canonical_sequence_count,
)
from kamerton_python_shared.runner.record_projection import content_identity

from ..runner.artifact_formats import PROTOCOL_FORMAT

TRAIN_CONTROL_ROLE = "train_sequence_control"
_TRAIN_CONTROL_SCHEMA = "kamerton.train-sequence-control/v1"
# The retained-file bound permits six shared state/freeze inputs plus at most 2045 input/target
# pairs (4096 retained files minus 6 shared divided by 2 files per pair).
_MAXIMUM_CYCLIC_TRAIN_PAIRS = 2045
MAXIMUM_SESSION_TRAIN_STEPS = 2_147_483_647
_MAXIMUM_UINT64 = (1 << 64) - 1
_STEP_PAIR_ROLE = re.compile(r"step_([0-9]{8})_(input|target)\Z", re.ASCII)
SHARED_TRAIN_INPUTS = frozenset(
    {
        "parameters",
        "optimizer_state_tensorpack",
        "optimizer_state",
        "neuron_reset_ledger",
        "initialization_record",
        "freeze_selection",
    }
)
FINAL_STATE_OUTPUTS = frozenset(
    {
        "next_parameters",
        "next_optimizer_state_tensorpack",
        "next_optimizer_state",
        "next_neuron_reset_ledger",
    }
)


@dataclass(frozen=True, slots=True)
class CyclicControlPlan:
    """Validated cyclic control artifact paired with its required session work limit."""

    reference: RequestArtifactReference
    session_work_limit: int


@dataclass(frozen=True, slots=True)
class TrainSequenceRoles:
    """Validated train step-pair role declarations and optional cyclic session control plan."""

    pairs: tuple[tuple[RequestArtifactReference, RequestArtifactReference], ...]
    control: CyclicControlPlan | None

    @property
    def cyclic(self) -> bool:
        return self.control is not None


def has_train_sequence_control(request: ParsedRequest) -> bool:
    """Return whether a request declares the cyclic train_sequence_control input role."""
    return any(reference.name == TRAIN_CONTROL_ROLE for reference in request.inputs)


def require_update_count_bound(previous_update_count: int, step_count: int) -> None:
    """Refuse any admitted update sequence whose final update_count would overflow UINT64."""
    if previous_update_count + step_count > _MAXIMUM_UINT64:
        raise ValueError("update sequence would overflow UINT64 update_count")


def _admit_control(
    references: dict[str, RequestArtifactReference], *, session_work_limit: int | None
) -> CyclicControlPlan | None:
    if TRAIN_CONTROL_ROLE not in references:
        return None
    if session_work_limit is None:
        raise ValueError("train_sequence_control is admitted only for session train")
    control = references[TRAIN_CONTROL_ROLE]
    if (control.contract_id, control.media_type) != PROTOCOL_FORMAT:
        raise ValueError("train_sequence_control requires the protocol JSON identity")
    return CyclicControlPlan(reference=control, session_work_limit=session_work_limit)


def _ordered_pairs(
    paired: set[str],
    references: dict[str, RequestArtifactReference],
    *,
    cyclic: bool,
) -> tuple[tuple[RequestArtifactReference, RequestArtifactReference], ...]:
    if any(_STEP_PAIR_ROLE.fullmatch(name) is None for name in paired) or len(paired) % 2:
        raise ValueError("train step roles must be exact eight-digit input/target pairs")
    pair_count = len(paired) // 2
    if cyclic and pair_count > _MAXIMUM_CYCLIC_TRAIN_PAIRS:
        raise ValueError("cyclic train distinct pair resource bound exceeded")
    expected = {
        f"step_{ordinal:08d}_{role}"
        for ordinal in range(pair_count)
        for role in ("input", "target")
    }
    if paired != expected:
        raise ValueError("train input/target ordinals must be paired and contiguous from zero")
    pairs = tuple(
        (references[f"step_{ordinal:08d}_input"], references[f"step_{ordinal:08d}_target"])
        for ordinal in range(pair_count)
    )
    if cyclic:
        identities = {
            (source.byte_count, source.sha256, target.byte_count, target.sha256)
            for source, target in pairs
        }
        if len(identities) != len(pairs):
            raise ValueError(
                "cyclic train pairs must have distinct input/target artifact identities"
            )
    return pairs


def train_sequence_roles(
    request: ParsedRequest, *, session_work_limit: int | None
) -> TrainSequenceRoles:
    """Validate train roles and optional session-only cyclic control before reading bytes."""
    return _sequence_roles(request, session_work_limit, FINAL_STATE_OUTPUTS)


def comparison_train_sequence_roles(
    request: ParsedRequest, *, session_work_limit: int | None
) -> TrainSequenceRoles:
    """A comparison publishes only trained parameters; it never produces a checkpoint."""
    return _sequence_roles(request, session_work_limit, frozenset({"next_parameters"}))


def _sequence_roles(
    request: ParsedRequest, session_work_limit: int | None, required_outputs: frozenset[str]
) -> TrainSequenceRoles:
    inputs = tuple(reference.name for reference in request.inputs)
    outputs = tuple(declaration.name for declaration in request.expected_outputs)
    if len(set(inputs)) != len(inputs) or len(set(outputs)) != len(outputs):
        raise ValueError("train artifact roles must be unique")
    if request.verb != "train":
        raise ValueError("train sequence roles require the train verb")
    input_set = set(inputs)
    optional = {"parameter_state_report", "last_reset_event"} & input_set
    references = {reference.name: reference for reference in request.inputs}
    control = _admit_control(references, session_work_limit=session_work_limit)
    control_roles = {TRAIN_CONTROL_ROLE} if control is not None else set()
    paired = input_set - SHARED_TRAIN_INPUTS - optional - control_roles
    if not input_set >= SHARED_TRAIN_INPUTS or not paired or set(outputs) != required_outputs:
        if required_outputs != FINAL_STATE_OUTPUTS:
            raise ValueError(
                "comparison train requires fresh state, input/target pairs and only "
                "next_parameters; no optimizer-state output"
            )
        raise ValueError(
            "train requires its shared state, at least one input/target pair and four final outputs"
        )
    pairs = _ordered_pairs(paired, references, cyclic=control is not None)
    return TrainSequenceRoles(pairs=pairs, control=control)


def parse_train_step_count(payload: bytes, pair_count: int, *, session_work_limit: int) -> int:
    """Admit canonical kamerton.train-sequence-control/v1 bytes and check session work limit."""
    step_count = parse_canonical_sequence_count(
        payload,
        schema=_TRAIN_CONTROL_SCHEMA,
        count_field="step_count",
        bounds=(pair_count, MAXIMUM_SESSION_TRAIN_STEPS),
        error_message=(
            f"train control requires its schema and integer K <= L <= {MAXIMUM_SESSION_TRAIN_STEPS}"
        ),
    )
    if step_count != session_work_limit:
        raise ValueError("train_sequence_control step_count differs from session_work_limit")
    return step_count


def admit_train_sequence_control(
    plan: TrainSequenceRoles,
    read_control: Callable[[RequestArtifactReference], bytes],
) -> int:
    """Read, authenticate via caller callback, and parse cyclic control before loading tensors."""
    if plan.control is None:
        return len(plan.pairs)
    payload = read_control(plan.control.reference)
    return parse_train_step_count(
        payload, len(plan.pairs), session_work_limit=plan.control.session_work_limit
    )


def train_step_record(
    ordinal: int,
    sources: tuple[RequestArtifactReference, RequestArtifactReference],
    loss: float,
    *,
    incoming_generation: str,
    outgoing_generation: str,
) -> dict[str, object]:
    """Project one closed protocol train_steps transition entry."""
    return {
        "step_ordinal": f"{ordinal:08d}",
        "input_artifact_identity": content_identity(sources[0]),
        "target_artifact_identity": content_identity(sources[1]),
        "loss": loss,
        "incoming_parameter_generation_id": incoming_generation,
        "outgoing_parameter_generation_id": outgoing_generation,
    }


class TrainSequenceTracker[LossHandle](Protocol):
    """Backend-free step cursor, prefix guard, deferred/immediate loss readback, and provenance."""

    @property
    def step_count(self) -> int: ...

    @property
    def completed(self) -> int: ...

    def pair_ordinal(self, ordinal: int) -> int: ...

    def record_step(
        self,
        ordinal: int,
        loss_handle: LossHandle,
        *,
        incoming_generation: str,
        outgoing_generation: str,
    ) -> None: ...

    def require_finalizable(self, *, partial: bool) -> int: ...

    def finalize_steps(self, *, outgoing_generation: str) -> list[dict[str, object]]: ...

    def clear(self) -> None: ...


class LinearTrainSequenceTracker[LossHandle]:
    """Linear step cursor that reads each binary32 loss immediately and retains all transitions."""

    def __init__(
        self,
        pair_sources: Sequence[tuple[RequestArtifactReference, RequestArtifactReference]],
        *,
        step_count: int,
        read_loss: Callable[[LossHandle], float],
    ) -> None:
        self._pair_sources = tuple(pair_sources)
        if (
            not self._pair_sources
            or type(step_count) is not int
            or step_count != len(self._pair_sources)
        ):
            raise ValueError("linear train sequence requires step_count equal to pair count")
        self.step_count = step_count
        self.completed = 0
        self._read_loss = read_loss
        self._steps: list[dict[str, object]] = []

    def pair_ordinal(self, ordinal: int) -> int:
        return ordinal

    def record_step(
        self,
        ordinal: int,
        loss_handle: LossHandle,
        *,
        incoming_generation: str,
        outgoing_generation: str,
    ) -> None:
        self._steps.append(
            train_step_record(
                ordinal,
                self._pair_sources[ordinal],
                self._read_loss(loss_handle),
                incoming_generation=incoming_generation,
                outgoing_generation=outgoing_generation,
            )
        )
        self.completed = ordinal + 1

    def require_finalizable(self, *, partial: bool) -> int:
        if partial:
            raise ValueError("partial training capture requires an admitted cyclic session")
        if self.completed != self.step_count:
            raise ValueError("training capture requires its complete admitted sequence")
        return self.completed

    def finalize_steps(self, *, outgoing_generation: str) -> list[dict[str, object]]:
        del outgoing_generation
        return list(self._steps)

    def clear(self) -> None:
        self._steps.clear()


class CyclicTrainSequenceTracker[LossHandle]:
    """Cyclic modulo-K cursor that retains only the final loss handle until session FINISH."""

    def __init__(
        self,
        pair_sources: Sequence[tuple[RequestArtifactReference, RequestArtifactReference]],
        *,
        step_count: int,
        read_loss: Callable[[LossHandle], float],
    ) -> None:
        self._pair_sources = tuple(pair_sources)
        if (
            not self._pair_sources
            or type(step_count) is not int
            or not len(self._pair_sources) <= step_count <= MAXIMUM_SESSION_TRAIN_STEPS
        ):
            raise ValueError(
                f"cyclic train sequence requires integer K <= L <= {MAXIMUM_SESSION_TRAIN_STEPS}"
            )
        self.step_count = step_count
        self.completed = 0
        self._read_loss = read_loss
        self._last: tuple[int, str, LossHandle] | None = None

    def pair_ordinal(self, ordinal: int) -> int:
        return ordinal % len(self._pair_sources)

    def record_step(
        self,
        ordinal: int,
        loss_handle: LossHandle,
        *,
        incoming_generation: str,
        outgoing_generation: str,
    ) -> None:
        del outgoing_generation
        self._last = (self.pair_ordinal(ordinal), incoming_generation, loss_handle)
        self.completed = ordinal + 1

    def require_finalizable(self, *, partial: bool) -> int:
        if partial:
            if not 1 <= self.completed <= self.step_count:
                raise ValueError(
                    "training capture requires a positive completed prefix within the step limit"
                )
            return self.completed
        if self.completed != self.step_count:
            raise ValueError("training capture requires its complete admitted sequence")
        return self.completed

    def finalize_steps(self, *, outgoing_generation: str) -> list[dict[str, object]]:
        if self._last is None:
            raise ValueError(
                "training capture requires a positive completed prefix within the step limit"
            )
        pair_ordinal, incoming, loss_handle = self._last
        return [
            train_step_record(
                pair_ordinal,
                self._pair_sources[pair_ordinal],
                self._read_loss(loss_handle),
                incoming_generation=incoming,
                outgoing_generation=outgoing_generation,
            )
        ]

    def clear(self) -> None:
        self._last = None


class PreparedTrainSessionBase[Output, LossHandle](PreparedOperationContext):
    """Shared train session work bounds, range execution, and finalization lifecycle."""

    _tracker: TrainSequenceTracker[LossHandle]
    _finished: bool

    def _init_train_tracker(
        self,
        pair_sources: Sequence[tuple[RequestArtifactReference, RequestArtifactReference]],
        *,
        step_count: int,
        cyclic: bool,
        read_loss: Callable[[LossHandle], float],
    ) -> None:
        tracker_type = CyclicTrainSequenceTracker if cyclic else LinearTrainSequenceTracker
        self._tracker = tracker_type(pair_sources, step_count=step_count, read_loss=read_loss)
        self._finished = False

    @property
    def work_limit(self) -> int:
        return self._tracker.step_count

    @property
    def completed_work(self) -> int:
        return self._tracker.completed

    @abstractmethod
    def _advance(self, ordinal: int) -> None: ...

    def run(self, count: int) -> None:
        self._require_active()
        execute_training_range(
            self.completed_work, count, self.work_limit, self._advance, self.close
        )

    @abstractmethod
    def _capture_final(self, completed: int) -> Output: ...

    def finish(self) -> Output:
        return self._finalize(partial=False)

    def finish_session(self) -> Output:
        """Capture a positive actual prefix only for an admitted cyclic train session."""
        return self._finalize(partial=True)

    def _finalize(self, *, partial: bool) -> Output:
        self._require_active()
        completed = self._tracker.require_finalizable(partial=partial)
        try:
            captured = self._capture_final(completed)
        except BaseException:
            self.close()
            raise
        self._finished = True
        return captured


__all__ = [
    "FINAL_STATE_OUTPUTS",
    "MAXIMUM_SESSION_TRAIN_STEPS",
    "SHARED_TRAIN_INPUTS",
    "TRAIN_CONTROL_ROLE",
    "CyclicControlPlan",
    "CyclicTrainSequenceTracker",
    "LinearTrainSequenceTracker",
    "PreparedTrainSessionBase",
    "TrainSequenceRoles",
    "TrainSequenceTracker",
    "admit_train_sequence_control",
    "has_train_sequence_control",
    "parse_train_step_count",
    "require_update_count_bound",
    "train_sequence_roles",
    "train_step_record",
]
