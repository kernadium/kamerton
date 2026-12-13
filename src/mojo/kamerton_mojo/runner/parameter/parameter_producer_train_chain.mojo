"""Authenticated parameter producer train chain."""

from std.collections import List
from std.memory import (
    bitcast,
)
from kamerton_mojo.runner.forward.forward_sequence_request import (
    MAXIMUM_SEQUENCE_SESSION_COUNT,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.report.report_parsing import (
    _ParsedReport,
)
from kamerton_mojo.runner.request.request_parsing import (
    _TokenCursor,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    closed,
    digest,
    equal,
    field,
    text,
)
from kamerton_mojo.runner.train.train_request import (
    TrainAdmissionSurface,
    admit_train_input_inventory,
    ordinal_text,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    RunnerJsonValue,
)
from kamerton_mojo.runner.parameter.parameter_producer_content import (
    reference_at,
    content,
)


def _require_stored_loss(value: RunnerJsonValue) raises OperationFailure:
    var lexeme: String
    var complete: Bool
    try:
        var cursor = _TokenCursor(value.tokens())
        lexeme = cursor.take_number()
        complete = cursor.at_end()
    except _:
        raise _io("train_producer_loss_requires_json_number")
    if not complete:
        raise _io("invalid_train_producer_stored_loss")
    var widened: Float64
    try:
        widened = Float64(lexeme)
    except _:
        raise _io("invalid_train_producer_loss_number")
    if (bitcast[DType.uint64](widened) & UInt64(0x7FF0000000000000)) == UInt64(
        0x7FF0000000000000
    ):
        raise _io("train_producer_loss_requires_finite_binary64")
    if Float64(Float32(widened)) != widened:
        raise _usage("train_producer_loss_must_widen_exact_stored_fp32")


@fieldwise_init
struct _StepGenerations(Copyable, Movable):
    var incoming: String
    var outgoing: String


def _require_step_fields(
    step: RunnerJsonValue,
    inputs: List[ArtifactReference],
    spelling: String,
) raises OperationFailure -> _StepGenerations:
    closed(
        step,
        [
            "step_ordinal",
            "input_artifact_identity",
            "target_artifact_identity",
            "loss",
            "incoming_parameter_generation_id",
            "outgoing_parameter_generation_id",
        ],
    )
    var incoming = digest(field(step, "incoming_parameter_generation_id"))
    var outgoing = digest(field(step, "outgoing_parameter_generation_id"))
    if text(field(step, "step_ordinal")) != spelling or outgoing == incoming:
        raise _usage(
            "train_producer_step_generations_or_ordinals_not_contiguous"
        )
    for role in ["input", "target"]:
        equal(
            field(step, role + "_artifact_identity"),
            content(reference_at(inputs, "step_" + spelling + "_" + role)),
            "train_producer_original_" + role,
        )
    _require_stored_loss(field(step, "loss"))
    return _StepGenerations(incoming=incoming, outgoing=outgoing)


def _cyclic_train_step_count(
    report: _ParsedReport,
    steps: List[RunnerJsonValue],
    *,
    before: String,
    after: String,
    before_count: UInt64,
    after_count: UInt64,
) raises OperationFailure -> UInt64:
    var inventory = admit_train_input_inventory(
        report.inputs, TrainAdmissionSurface.session
    )
    var pair_count = inventory.pair_count
    if after_count <= before_count:
        raise _usage("cyclic_train_producer_count_outside_bounds")
    var completed = after_count - before_count
    if completed > UInt64(MAXIMUM_SEQUENCE_SESSION_COUNT):
        raise _usage("cyclic_train_producer_count_outside_bounds")
    if len(steps) != 1:
        raise _usage("cyclic_train_producer_requires_single_final_step")
    var expected_ordinal = Int((completed - UInt64(1)) % UInt64(pair_count))
    var spelling = ordinal_text(expected_ordinal)
    var gens = _require_step_fields(steps[0], report.inputs, spelling)
    if gens.outgoing != after:
        raise _usage(
            "train_producer_final_step_generation_differs_from_outer_after"
        )
    if (completed == UInt64(1) and gens.incoming != before) or (
        completed > UInt64(1) and gens.incoming == before
    ):
        raise _usage(
            "train_producer_step_generations_or_ordinals_not_contiguous"
        )
    return completed


def _train_step_count(
    report: _ParsedReport,
    *,
    before: String,
    after: String,
    before_count: UInt64,
    after_count: UInt64,
) raises OperationFailure -> UInt64:
    var steps = array(field(report.provenance, "train_steps"))
    for artifact in report.inputs:
        if artifact.name() == "train_sequence_control":
            return _cyclic_train_step_count(
                report,
                steps,
                before=before,
                after=after,
                before_count=before_count,
                after_count=after_count,
            )
    if len(steps) == 0 or len(steps) > 100000000:
        raise _usage("train_producer_requires_nonempty_step_chain")
    var previous = before
    for ordinal in range(len(steps)):
        var spelling = ordinal_text(ordinal)
        var gens = _require_step_fields(steps[ordinal], report.inputs, spelling)
        if gens.incoming != previous:
            raise _usage(
                "train_producer_step_generations_or_ordinals_not_contiguous"
            )
        previous = gens.outgoing
    if previous != after:
        raise _usage(
            "train_producer_final_step_generation_differs_from_outer_after"
        )
    return UInt64(len(steps))
