"""Backend-neutral ordinary train lifetime; no numerical state or engine dispatch."""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration.ryu_js_formatter_ffi import (
    _format_canonical_number,
)
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.operation_failure import OperationFailure, _io, _usage
from kamerton_mojo.runner.snapshot.snapshot_inventory import (
    _append_content_identity,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.train.train_request import TrainSequenceMode
from kamerton_mojo.runner.types import ArtifactReference, RunnerJsonValue


def step_record_from_loss_bits(
    *,
    ordinal: String,
    input: ArtifactReference,
    target: ArtifactReference,
    before: String,
    after: String,
    loss_bits: List[UInt64],
) raises OperationFailure -> RunnerJsonValue:
    """Encode one canonical train_steps provenance record from stored scalar FP32 loss bits."""
    if len(loss_bits) != 1 or loss_bits[0] > UInt64(UInt32.MAX):
        raise _io("train_loss_requires_actual_stored_scalar_fp32")
    var loss = Float64(bitcast[DType.float32](UInt32(loss_bits[0])))
    var spelling: String
    try:
        spelling = _format_canonical_number(loss)
    except _:
        raise _io("train_stored_loss_json_encoding_failed")
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"incoming_parameter_generation_id":')
    _append_json_string(bytes, before)
    _append_ascii(bytes, ',"input_artifact_identity":')
    _append_content_identity(bytes, input)
    _append_ascii(
        bytes, ',"loss":' + spelling + ',"outgoing_parameter_generation_id":'
    )
    _append_json_string(bytes, after)
    _append_ascii(bytes, ',"step_ordinal":')
    _append_json_string(bytes, ordinal)
    _append_ascii(bytes, ',"target_artifact_identity":')
    _append_content_identity(bytes, target)
    _append_ascii(bytes, "}")
    return _json_value(bytes)


def encode_single_step_records(
    record: RunnerJsonValue,
) raises OperationFailure -> List[UInt8]:
    """Wrap one canonical step record in a single-element JSON array."""
    var records = List[UInt8]()
    _append_ascii(records, "[")
    for byte in canonical(record):
        records.append(byte)
    _append_ascii(records, "]")
    return records^


@fieldwise_init
struct LastCompletedTrainStep(Copyable, Movable):
    """O(1) slot holding the latest completed cyclic train-step transition."""

    var pair_index: Int
    var before_generation: String
    var after_generation: String


struct TrainProgress(Movable):
    var limit: Int
    var completed: Int
    var poisoned: Bool
    var mode: TrainSequenceMode
    var records: List[UInt8]
    var last_step: Optional[LastCompletedTrainStep]

    def __init__(
        out self,
        limit: Int,
        mode: TrainSequenceMode,
    ):
        self.limit = limit
        self.completed = 0
        self.poisoned = False
        self.mode = mode
        self.records = List[UInt8]()
        if mode == TrainSequenceMode.contiguous:
            _append_ascii(self.records, "[")
        self.last_step = Optional[LastCompletedTrainStep]()

    def is_cyclic(self) -> Bool:
        return self.mode == TrainSequenceMode.cyclic_session

    def reserve(mut self, count: Int) raises OperationFailure -> Int:
        if self.poisoned or count < 1 or count > self.limit - self.completed:
            raise _usage("train_prefix_exceeds_live_allowance")
        self.poisoned = True
        return self.completed

    def record_cyclic_step(
        mut self,
        *,
        pair_index: Int,
        before_generation: String,
        after_generation: String,
    ):
        self.last_step = Optional(
            LastCompletedTrainStep(
                pair_index=pair_index,
                before_generation=before_generation,
                after_generation=after_generation,
            )
        )

    def record_contiguous_step(
        mut self,
        *,
        ordinal: Int,
        ordinal_spelling: String,
        input_ref: ArtifactReference,
        target_ref: ArtifactReference,
        before_generation: String,
        after_generation: String,
        loss_bits: List[UInt64],
    ) raises OperationFailure:
        var record = step_record_from_loss_bits(
            ordinal=ordinal_spelling,
            input=input_ref,
            target=target_ref,
            before=before_generation,
            after=after_generation,
            loss_bits=loss_bits,
        )
        if ordinal != 0:
            _append_ascii(self.records, ",")
        for byte in canonical(record):
            self.records.append(byte)

    def complete(mut self, count: Int) -> UInt64:
        self.completed += count
        self.poisoned = False
        return UInt64(self.completed)

    def finish_cyclic_last_step(
        mut self,
    ) raises OperationFailure -> LastCompletedTrainStep:
        if (
            not self.is_cyclic()
            or self.poisoned
            or self.completed < 1
            or self.completed > self.limit
            or not self.last_step
        ):
            raise _usage("train_finish_requires_positive_prefix")
        self.poisoned = True
        return self.last_step.take()

    def finish_contiguous_records(
        mut self,
    ) raises OperationFailure -> List[UInt8]:
        if self.is_cyclic() or self.poisoned or self.completed != self.limit:
            raise _usage("train_finish_requires_complete_live_owner")
        self.poisoned = True
        _append_ascii(self.records, "]")
        var records = self.records^
        self.records = List[UInt8]()
        return records^
