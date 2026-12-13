"""Sole current request-local frozen-cohort leaf, authenticated before strict canonical decoding."""

from std.collections import List
from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.optimizer import OptimizerFreezeSelection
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


def _frozen_cohort_ordinals(
    values: List[RunnerJsonValue],
) raises OperationFailure -> List[UInt64]:
    var ordinals = List[UInt64]()
    for index in range(len(values)):
        var number: String
        try:
            number = text(values[index])
        except _:
            raise _usage("freeze_cohort_ordinal_requires_decimal_string")
        if number == "0":
            ordinals.append(UInt64(0))
        else:
            try:
                ordinals.append(_positive_byte_count(number))
            except _:
                raise _usage(
                    "freeze_cohort_ordinal_is_not_canonical_unsigned_decimal"
                )
    return ordinals^


def admit_freeze_selection(
    payload: RunnerInputPayload, model: ModelConfiguration
) raises OperationFailure -> OptimizerFreezeSelection:
    var value = admit_selection_leaf(payload, "freeze_selection")
    var values: List[RunnerJsonValue]
    try:
        closed(value, ["frozen_cohort_ordinals"])
        values = array(field(value, "frozen_cohort_ordinals"))
    except _:
        raise _usage("invalid_freeze_selection_leaf_shape")
    var ordinals = _frozen_cohort_ordinals(values)
    try:
        return OptimizerFreezeSelection(model, ordinals)
    except _:
        raise _usage(
            "freeze_cohort_ordinals_outside_plan_or_not_ascending_unique"
        )
