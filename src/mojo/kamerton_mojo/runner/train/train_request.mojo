"""Contiguous and cyclic eight-digit train-pair grammar, independent of transport order."""

from std.collections import Dict, List
from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.train.training_request import (
    require_named_inputs,
    require_training_checkpoint_outputs,
    require_training_input,
    training_configuration,
)
from kamerton_mojo.runner.types import ArtifactReference, EngineRequest


# derived: shared PROTOCOL-001 ordinary input-list bound (4096 - 6) / 2.
comptime MAXIMUM_CYCLIC_TRAIN_PAIRS = (4096 - 6) // 2


@fieldwise_init
struct TrainAdmissionSurface(Copyable, Equatable, ImplicitlyCopyable, Movable):
    """Explicit admission surface: one-shot CLI train vs ordinary session train."""

    var _value: UInt8
    comptime one_shot = Self(0)
    comptime session = Self(1)

    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value


@fieldwise_init
struct TrainSequenceMode(Copyable, Equatable, ImplicitlyCopyable, Movable):
    """Explicit train request mode: contiguous 1-to-1 pairs vs cyclic session."""

    var _value: UInt8
    comptime contiguous = Self(0)
    comptime cyclic_session = Self(1)

    def __eq__(self, other: Self) -> Bool:
        return self._value == other._value

    def __ne__(self, other: Self) -> Bool:
        return self._value != other._value


@fieldwise_init
struct _TrainRoleScan(Movable):
    var step_roles: Int
    var control_reference: Optional[ArtifactReference]


@fieldwise_init
struct TrainInventory(Movable):
    var mode: TrainSequenceMode
    var pair_count: Int
    var control_reference: Optional[ArtifactReference]


@fieldwise_init
struct TrainAdmission(Movable):
    var configuration: ConfigurationRecord
    var mode: TrainSequenceMode
    var pair_count: Int
    var step_count: Int
    var control_reference: Optional[ArtifactReference]


def require_protocol_json_artifact(
    reference: ArtifactReference, *, refusal: String
) raises OperationFailure:
    """Require the single canonical engine-protocol JSON contract and media type."""
    if (
        reference.contract_id() != "kamerton:engine_protocol:1.0"
        or reference.media_type() != "application/json"
    ):
        raise _usage(refusal)


def has_train_sequence_control(request: EngineRequest) -> Bool:
    for reference in request.inputs():
        if reference.name() == "train_sequence_control":
            return True
    return False


def step_ordinal(role: String) raises OperationFailure -> Int:
    var bytes = role.as_bytes()
    if (
        (len(bytes) != 19 and len(bytes) != 20)
        or String(role[byte=0:5]) != "step_"
        or bytes[13] != UInt8(ord("_"))
    ):
        raise _usage("invalid_train_step_role")
    var suffix = String(role[byte=14:])
    if suffix != "input" and suffix != "target":
        raise _usage("invalid_train_step_role")
    var ordinal = 0
    for index in range(5, 13):
        if bytes[index] < UInt8(ord("0")) or bytes[index] > UInt8(ord("9")):
            raise _usage("train_step_ordinal_requires_eight_ascii_digits")
        ordinal = 10 * ordinal + Int(bytes[index] - UInt8(ord("0")))
    return ordinal


def ordinal_text(ordinal: Int) -> String:
    var digits = String(ordinal)
    if len(digits.as_bytes()) >= 8:
        return digits
    return String("0") * (8 - len(digits.as_bytes())) + digits


def _require_train_shared_inputs(
    request: EngineRequest,
) raises OperationFailure:
    require_named_inputs(
        request.inputs(),
        [
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
            "initialization_record",
            "freeze_selection",
        ],
        "missing_train_shared_input:",
    )


def _admit_train_input_roles(
    references: List[ArtifactReference],
    surface: TrainAdmissionSurface,
) raises OperationFailure -> _TrainRoleScan:
    var step_roles = 0
    var control_reference = Optional[ArtifactReference]()
    for reference in references:
        var role = reference.name()
        if len(role.as_bytes()) >= 5 and String(role[byte=0:5]) == "step_":
            _ = step_ordinal(role)
            step_roles += 1
            require_training_input(
                "input", reference.contract_id(), reference.media_type()
            )
        elif role == "train_sequence_control":
            if surface != TrainAdmissionSurface.session:
                raise _usage("train_sequence_control_requires_ordinary_session")
            require_protocol_json_artifact(
                reference, refusal="train_sequence_control_format_mismatch"
            )
            if control_reference:
                raise _usage("duplicate_train_sequence_control")
            control_reference = Optional(reference)
        elif (
            role == "parameters"
            or role == "optimizer_state"
            or role == "optimizer_state_tensorpack"
            or role == "neuron_reset_ledger"
            or role == "initialization_record"
            or role == "freeze_selection"
            or role == "last_reset_event"
            or role == "parameter_state_report"
        ):
            require_training_input(
                role, reference.contract_id(), reference.media_type()
            )
        else:
            raise _usage("unknown_train_shared_input")
    return _TrainRoleScan(step_roles, control_reference^)


def _pair_identity_key(
    *, input_ref: ArtifactReference, target_ref: ArtifactReference
) -> String:
    var in_bc = input_ref.byte_count()
    var in_sha = input_ref.sha256()
    var tg_bc = target_ref.byte_count()
    var tg_sha = target_ref.sha256()
    return (
        String(in_bc.byte_length())
        + ":"
        + in_bc
        + ":"
        + in_sha
        + ":"
        + String(tg_bc.byte_length())
        + ":"
        + tg_bc
        + ":"
        + tg_sha
    )


def _require_complete_distinct_pairs(
    *,
    inputs: List[Optional[ArtifactReference]],
    targets: List[Optional[ArtifactReference]],
    count: Int,
    mode: TrainSequenceMode,
) raises OperationFailure:
    var seen_pairs = Dict[String, Bool]()
    for ordinal in range(count):
        if not inputs[ordinal] or not targets[ordinal]:
            raise _usage("incomplete_train_step_pair")
        if mode == TrainSequenceMode.cyclic_session:
            var key = _pair_identity_key(
                input_ref=inputs[ordinal].value(),
                target_ref=targets[ordinal].value(),
            )
            if key in seen_pairs:
                raise _usage("cyclic_train_pairs_must_be_distinct")
            seen_pairs[key] = True


def require_distinct_train_pair_closure(
    references: List[ArtifactReference],
    count: Int,
    mode: TrainSequenceMode,
) raises OperationFailure:
    """Verify contiguous 0..count-1 step pairs and optional 4-tuple distinctness."""
    var inputs = List[Optional[ArtifactReference]](length=count, fill=None)
    var targets = List[Optional[ArtifactReference]](length=count, fill=None)
    for reference in references:
        var role = reference.name()
        if len(role.as_bytes()) < 5 or String(role[byte=0:5]) != "step_":
            continue
        var ordinal = step_ordinal(role)
        if ordinal >= count:
            raise _usage("train_step_ordinals_must_be_contiguous_from_zero")
        if String(role[byte=14:]) == "input":
            if inputs[ordinal]:
                raise _usage("duplicate_train_step_input")
            inputs[ordinal] = Optional(reference)
        else:
            if targets[ordinal]:
                raise _usage("duplicate_train_step_target")
            targets[ordinal] = Optional(reference)
    _require_complete_distinct_pairs(
        inputs=inputs, targets=targets, count=count, mode=mode
    )


def _require_train_final_outputs(
    request: EngineRequest,
) raises OperationFailure:
    require_training_checkpoint_outputs(
        request,
        "train_requires_four_final_outputs",
        "missing_train_final_output:",
    )


def admit_train_input_inventory(
    references: List[ArtifactReference],
    surface: TrainAdmissionSurface,
) raises OperationFailure -> TrainInventory:
    """Single role, K-bound, contiguous pair, and distinct-tuple validator for train."""
    var scan = _admit_train_input_roles(references, surface)
    var mode = (
        TrainSequenceMode.cyclic_session if scan.control_reference else TrainSequenceMode.contiguous
    )
    if scan.step_roles == 0 or scan.step_roles % 2 != 0:
        raise _usage("train_requires_nonempty_complete_pairs")
    var count = scan.step_roles // 2
    if (
        mode == TrainSequenceMode.cyclic_session
        and count > MAXIMUM_CYCLIC_TRAIN_PAIRS
    ):
        raise _usage("cyclic_train_pair_count_exceeds_bound")
    require_distinct_train_pair_closure(references, count, mode)
    return TrainInventory(mode, count, scan.control_reference.copy())


def admit_train(
    request: EngineRequest,
    surface: TrainAdmissionSurface = TrainAdmissionSurface.one_shot,
) raises OperationFailure -> TrainAdmission:
    if request.verb() != "train":
        raise _usage("train_verb_required")
    var configuration = training_configuration(request)
    _require_train_shared_inputs(request)
    var inventory = admit_train_input_inventory(request.inputs(), surface)
    _require_train_final_outputs(request)
    return TrainAdmission(
        configuration=configuration^,
        mode=inventory.mode,
        pair_count=inventory.pair_count,
        step_count=inventory.pair_count,
        control_reference=inventory.control_reference.copy(),
    )
