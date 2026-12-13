"""Authentication-first current reset coordinate leaf, not a historical event decoder."""

from std.collections import List
from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.optimizer.reset.reset_types import (
    OptimizerResetCoordinate,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _usage,
)
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    closed,
    field,
    text,
)
from kamerton_mojo.runner.selection_leaf_admission import admit_selection_leaf
from kamerton_mojo.runner.types import RunnerJsonValue


def _ordinal(value: RunnerJsonValue) raises OperationFailure -> UInt64:
    var spelling: String
    try:
        spelling = text(value)
    except _:
        raise _usage("reset_coordinate_requires_decimal_string")
    if spelling == "0":
        return UInt64(0)
    try:
        return _positive_byte_count(spelling)
    except _:
        raise _usage("reset_coordinate_is_not_canonical_unsigned_decimal")


def admit_reset_selection(
    payload: RunnerInputPayload, model: ModelConfiguration
) raises OperationFailure -> List[OptimizerResetCoordinate]:
    var value = admit_selection_leaf(payload, "reset_selection")
    var values: List[RunnerJsonValue]
    try:
        closed(value, ["selected_coordinates"])
        values = array(field(value, "selected_coordinates"))
    except _:
        raise _usage("invalid_reset_selection_leaf_shape")
    if len(values) == 0:
        raise _usage("reset_selection_requires_nonempty_coordinates")
    var coordinates = List[OptimizerResetCoordinate]()
    var previous_block = UInt64(0)
    var previous_intermediate = UInt64(0)
    for index in range(len(values)):
        try:
            closed(values[index], ["block_number", "intermediate_index"])
        except _:
            raise _usage("invalid_reset_coordinate_shape")
        var block = _ordinal(field(values[index], "block_number"))
        var intermediate = _ordinal(field(values[index], "intermediate_index"))
        if (
            block >= UInt64(model.block_count())
            or intermediate >= UInt64(model.intermediate_width())
            or index > 0
            and (
                block < previous_block
                or block == previous_block
                and intermediate <= previous_intermediate
            )
        ):
            raise _usage(
                "reset_coordinates_outside_plan_or_not_ascending_unique"
            )
        coordinates.append(OptimizerResetCoordinate(block, intermediate))
        previous_block = block
        previous_intermediate = intermediate
    return coordinates^
