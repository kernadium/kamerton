"""Shared ordinary sequence decode, native-work checks and final publication."""

from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine.forward_work_witness import (
    forward_projection_count,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.forward.forward_sequence_request import (
    forward_sequence_role,
    forward_sequence_pass_identity,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.forward.forward_request import ForwardAdmission
from kamerton_mojo.runner.tensor_artifacts import (
    _InputRoleIndex,
    decode_tensor_view,
    encode_tensor_view,
)
from kamerton_mojo.runner.types import EngineRequest, RunnerJsonValue


def decode_forward_sequence_inputs(
    inputs: List[RunnerInputPayload],
    admission: ForwardAdmission,
) raises OperationFailure -> List[TensorView]:
    var length = admission.sequence_input_count
    ref configuration = admission.configuration
    var model = configuration.model_configuration()
    var workload = configuration._workload.value()
    var batches = List[TensorView](capacity=length)
    var roles = _InputRoleIndex(inputs)
    for ordinal in range(length):
        batches.append(
            decode_tensor_view(
                inputs[roles.position(inputs, forward_sequence_role(ordinal))],
                "input",
                [UInt64(workload.batch_size()), UInt64(model.input_width())],
                "fp32",
            )
        )
    return batches^


def require_forward_sequence_work(
    actual: UInt64, before: UInt64, blocks: Int
) raises OperationFailure:
    if actual - before != forward_projection_count(blocks):
        raise OperationFailure(
            1, False, "forward_sequence_native_work_mismatch"
        )


def require_forward_sequence_total(
    actual: UInt64, before: UInt64, count: Int, blocks: Int
) raises OperationFailure:
    # derived: authenticated N times GRAPH-001 (input+head+3 projections/block).
    # Per-pass checks imply this for the common loop; the whole-loop witness
    # additionally exposes shortened/direct-owner invocation accounting.
    if actual - before != UInt64(count) * forward_projection_count(blocks):
        raise OperationFailure(
            1, False, "forward_sequence_total_native_work_mismatch"
        )


def execute_forward_sequence[
    OwnerType: Movable,
    InputType: Movable,
    ResultType: Movable & Deinitable,
    predict: def(
        mut OwnerType, InputType, String
    ) thin raises OperationFailure -> ResultType,
    projection_count: def(OwnerType) thin -> UInt64,
](
    mut owner: OwnerType,
    batches: List[InputType],
    admission: ForwardAdmission,
) raises OperationFailure -> ResultType:
    return execute_forward_prefix[
        OwnerType, InputType, ResultType, predict, projection_count
    ](owner, batches, admission, 0, admission.sequence_count)


def execute_forward_prefix[
    OwnerType: Movable,
    InputType: Movable,
    ResultType: Movable & Deinitable,
    predict: def(
        mut OwnerType, InputType, String
    ) thin raises OperationFailure -> ResultType,
    projection_count: def(OwnerType) thin -> UInt64,
](
    mut owner: OwnerType,
    batches: List[InputType],
    admission: ForwardAdmission,
    start: Int,
    count: Int,
) raises OperationFailure -> ResultType:
    # The authenticated N is borrowed intact, not a separate adapter loop count.
    var length = admission.sequence_input_count
    if (
        length < 1
        or len(batches) != length
        or start < 0
        or count < 1
        or start > admission.sequence_count
        or count > admission.sequence_count - start
    ):
        raise OperationFailure(
            1, False, "forward_sequence_input_count_mismatch"
        )
    var blocks = Int(
        admission.configuration.model_configuration().block_count()
    )
    var initial_work = projection_count(owner)
    var final = Optional[ResultType]()
    for ordinal in range(start, start + count):
        var before = projection_count(owner)
        final = predict(
            owner,
            batches[ordinal % length],
            forward_sequence_pass_identity(ordinal),
        )
        require_forward_sequence_work(projection_count(owner), before, blocks)
    require_forward_sequence_total(
        projection_count(owner), initial_work, count, blocks
    )
    if not final:
        raise OperationFailure(
            1, False, "forward_sequence_has_no_completed_output"
        )
    return final.take()


struct PreparedForwardSequence[
    OwnerType: Movable & Deinitable,
    InputType: Movable & Deinitable,
    ResultType: Movable & Deinitable,
    predict: def(
        mut OwnerType, InputType, String
    ) thin raises OperationFailure -> ResultType,
    projection_count: def(OwnerType) thin -> UInt64,
](Movable):
    """The ordinary sequence owner survives prefixes; failure poisons its lifetime."""

    var _owner: Self.OwnerType
    var _batches: List[Self.InputType]
    var _admission: ForwardAdmission
    var _completed: Int
    var _poisoned: Bool
    var _final: Optional[Self.ResultType]

    def __init__(
        out self,
        var owner: Self.OwnerType,
        var batches: List[Self.InputType],
        var admission: ForwardAdmission,
    ):
        self._owner = owner^
        self._batches = batches^
        self._admission = admission^
        self._completed = 0
        self._poisoned = False
        self._final = None

    def work_limit(self) -> Int:
        return self._admission.sequence_count

    def run(mut self, count: Int) raises OperationFailure -> UInt64:
        if self._poisoned:
            raise OperationFailure(4, False, "forward_sequence_owner_poisoned")
        # Reserve before execution; a partial failure cannot be resumed or retried.
        self._poisoned = True
        self._final = execute_forward_prefix[
            Self.OwnerType,
            Self.InputType,
            Self.ResultType,
            Self.predict,
            Self.projection_count,
        ](self._owner, self._batches, self._admission, self._completed, count)
        self._completed += count
        self._poisoned = False
        return UInt64(self._completed)

    def finish(
        mut self, allow_forward_prefix_finish: Bool = False
    ) raises OperationFailure -> Self.ResultType:
        if (
            self._poisoned
            or self._completed < 1
            or self._completed > self.work_limit()
            or not allow_forward_prefix_finish
            and self._completed != self.work_limit()
            or not self._final
        ):
            raise OperationFailure(
                2, False, "forward_sequence_incomplete_finish"
            )
        self._poisoned = True
        return self._final.take()


def publish_forward_sequence(
    request: EngineRequest, output: TensorView
) raises OperationFailure -> PreparedGraphArtifacts:
    var outputs = List[RunnerOutputPayload]()
    try:
        outputs.append(
            RunnerOutputPayload(
                request.expected_outputs()[0],
                encode_tensor_view("output", output),
            )
        )
    except _:
        raise OperationFailure(
            1, False, "forward_sequence_output_encoding_failed"
        )
    return PreparedGraphArtifacts(outputs^, Optional[RunnerJsonValue]())
