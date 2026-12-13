"""Shared authenticated optimizer-state construction and q8 fixtures."""

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal

from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    STATUS_INVALID_Q8_STATE,
)
from kamerton_mojo.optimizer import (
    OptimizerMomentKind,
    OptimizerMomentStorageKind,
    OptimizerParameterSource,
    OptimizerState,
    OptimizerStateError,
    create_state,
)
from kamerton_mojo.optimizer.q8.q8_codebooks import _q8_codebook_upload_request
from kamerton_mojo.optimizer.state import OptimizerMomentStorage
from kamerton_mojo.runner.optimizer.cpu_optimizer_parallel import (
    cpu_encode_q8_moment,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from tests.graph.graph_forward_support import _initialize, _model


comptime _WRONG_COUNT = UInt8(1)
comptime _WRONG_NAME = UInt8(2)
comptime _WRONG_SHAPE = UInt8(3)
comptime _INVALID_GENERATION = UInt8(4)
comptime _NONFINITE_VALUE = UInt8(5)


struct _FaultingParameterSource(Movable, OptimizerParameterSource):
    """One deterministic adjacent mutation of the engine-backed source port."""

    var _source: _EngineParameterSource
    var _fault: UInt8

    def __init__(out self, var source: _EngineParameterSource, fault: UInt8):
        self._source = source^
        self._fault = fault

    def parameter_count(self) raises OptimizerStateError -> UInt64:
        var count = self._source.parameter_count()
        if self._fault == _WRONG_COUNT:
            return count - 1
        return count

    def parameter_generation_id(self) raises OptimizerStateError -> String:
        if self._fault == _INVALID_GENERATION:
            return "G"
        return self._source.parameter_generation_id()

    def parameter_name_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> String:
        if self._fault == _WRONG_NAME and parameter_index == 0:
            return "foreign.weight"
        return self._source.parameter_name_at(parameter_index)

    def parameter_shape_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> List[UInt64]:
        if self._fault == _WRONG_SHAPE and parameter_index == 0:
            return [UInt64(1)]
        return self._source.parameter_shape_at(parameter_index)

    def parameter_logical_bits_at(
        self, parameter_index: UInt64, logical_index: UInt64
    ) raises OptimizerStateError -> UInt64:
        if (
            self._fault == _NONFINITE_VALUE
            and parameter_index == 0
            and logical_index == 0
        ):
            return UInt64(0x7F800000)
        return self._source.parameter_logical_bits_at(
            parameter_index, logical_index
        )


def _optimizer_configuration(
    identifier: String,
) raises -> OptimizerConfiguration:
    try:
        return OptimizerConfiguration(
            OptimizerVariant.from_identifier(identifier),
            0.001,
            0.9,
            0.95,
            0.00000001,
            0.1,
        )
    except error:
        raise Error(
            "unexpected_optimizer_configuration_refusal:" + error.identifier()
        )


def _source(
    model: ModelConfiguration, parameter_seed: UInt64 = 0
) raises -> _EngineParameterSource:
    var engine = _initialize(model, parameter_seed)
    return _EngineParameterSource(engine^)


def _create(
    configuration: OptimizerConfiguration,
    model: ModelConfiguration,
    source: _EngineParameterSource,
) raises -> OptimizerState:
    try:
        return create_state(configuration, model, source)
    except error:
        raise Error("unexpected_optimizer_state_refusal:" + error.identifier())


def _source_generation(source: _EngineParameterSource) raises -> String:
    try:
        return source.parameter_generation_id()
    except error:
        raise Error(
            "unexpected_source_generation_refusal:" + error.identifier()
        )


def _parameter_name(state: OptimizerState, index: UInt64) raises -> String:
    try:
        return state.parameter_name_at(index)
    except error:
        raise Error("unexpected_parameter_name_refusal:" + error.identifier())


def _parameter_shape(
    state: OptimizerState, index: UInt64
) raises -> List[UInt64]:
    try:
        return state.parameter_shape_at(index)
    except error:
        raise Error("unexpected_parameter_shape_refusal:" + error.identifier())


def _storage_kind(
    state: OptimizerState, index: UInt64, kind: OptimizerMomentKind
) raises -> OptimizerMomentStorageKind:
    try:
        return state.moment_storage_kind_at(index, kind)
    except error:
        raise Error("unexpected_storage_kind_refusal:" + error.identifier())


def _fp32_bits(
    state: OptimizerState, index: UInt64, kind: OptimizerMomentKind
) raises -> List[UInt32]:
    try:
        return state.moment_fp32_bits_at(index, kind)
    except error:
        raise Error("unexpected_fp32_state_refusal:" + error.identifier())


def _q8_codes(
    state: OptimizerState, index: UInt64, kind: OptimizerMomentKind
) raises -> List[UInt8]:
    try:
        return state.moment_q8_codes_at(index, kind)
    except error:
        raise Error("unexpected_q8_code_refusal:" + error.identifier())


def _q8_scales(
    state: OptimizerState, index: UInt64, kind: OptimizerMomentKind
) raises -> List[UInt32]:
    try:
        return state.moment_q8_scale_bits_at(index, kind)
    except error:
        raise Error("unexpected_q8_scale_refusal:" + error.identifier())


def _product_bits(
    state: OptimizerState,
    kind: OptimizerMomentKind,
    cohort_ordinal: UInt64,
) raises -> UInt32:
    try:
        return state.cohort_product_bits_at(kind, cohort_ordinal)
    except error:
        raise Error("unexpected_cohort_product_refusal:" + error.identifier())


def _element_count(dimensions: List[UInt64]) -> UInt64:
    var count = UInt64(1)
    for dimension in dimensions:
        count *= dimension
    return count


def _all_u32(values: List[UInt32], expected: UInt32) -> Bool:
    for value in values:
        if value != expected:
            return False
    return True


def _all_u8(values: List[UInt8], expected: UInt8) -> Bool:
    for value in values:
        if value != expected:
            return False
    return True


def _first_parameter_state(
    model: ModelConfiguration,
) raises -> OptimizerState:
    var source = _source(model)
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    return _create(configuration, model, source)


def _codec_encoded(
    values: List[UInt32], kind: OptimizerMomentKind
) raises -> OptimizerMomentStorage:
    var second_moment = Int32(
        1
    ) if kind == OptimizerMomentKind.second else Int32(0)
    var zero_code = UInt8(0) if second_moment != 0 else UInt8(127)
    var logical = List[Float32](capacity=len(values))
    for word in values:
        logical.append(bitcast[DType.float32](word))
    var prior_codes = List[UInt8](length=len(values), fill=zero_code)
    var blocks = (len(values) + 255) // 256
    var prior_scales = List[Float32](length=blocks, fill=Float32(0))
    var touched = List[UInt8](length=blocks, fill=UInt8(1))
    var cb_req = _q8_codebook_upload_request()
    var cb = (
        cb_req.unsigned.copy() if second_moment != 0 else cb_req.signed.copy()
    )
    var encoded = cpu_encode_q8_moment(
        logical,
        prior_codes,
        prior_scales,
        cb,
        touched,
        second_moment,
        STATUS_INVALID_Q8_STATE,
    )
    if encoded.status != 0:
        raise Error("unexpected_q8_encode_refusal:" + String(encoded.status))
    var code_slot = encoded.codes.take()
    var scale_slot = encoded.scales.take()
    var out_codes = code_slot.data.copy()
    var out_scale_f32 = scale_slot.data.copy()
    var out_scales = List[UInt32](capacity=len(out_scale_f32))
    for scale in out_scale_f32:
        out_scales.append(bitcast[DType.uint32](scale))
    var empty = List[UInt32]()
    return OptimizerMomentStorage(
        OptimizerMomentStorageKind.blockwise_q8,
        kind,
        empty^,
        out_codes^,
        out_scales^,
    )


def _refusal(fault: UInt8) raises -> String:
    var model = _model(
        output_bias=False,
        output_width=1,
        input_width=2,
        model_width=2,
        intermediate_width=3,
    )
    var source = _source(model)
    var faulting = _FaultingParameterSource(source^, fault)
    var configuration = _optimizer_configuration("adamw32")
    try:
        _ = create_state(configuration, model, faulting)
    except error:
        return error.identifier()
    return "not_refused"


def _signed_q8_known_answer_values() -> List[UInt32]:
    var values: List[UInt32] = [
        0xBF800000,
        0xBF000000,
        0xBDCCCCCD,
        0xBC23D70A,
        0xB8D1B717,
        0x80000000,
        0,
        0x38D1B717,
        0x3C23D70A,
        0x3DCCCCCD,
        0x3F000000,
        0x3F800000,
    ]
    for _ in range(12, 256):
        values.append(UInt32(0))
    values.append(UInt32(0x80000000))
    return values^


def _assert_signed_q8_scale_one_and_zero_tail(
    encoded: OptimizerMomentStorage,
) raises:
    var codes: List[UInt8]
    var scales: List[UInt32]
    try:
        codes = encoded.q8_codes()
        scales = encoded.q8_scale_bits()
    except error:
        raise Error("unexpected_q8_read_refusal:" + error.identifier())
    var expected: List[UInt8] = [
        0,
        35,
        64,
        96,
        120,
        127,
        127,
        134,
        158,
        190,
        219,
        255,
    ]
    for index in range(len(expected)):
        assert_equal(codes[index], expected[index])
    assert_equal(codes[256], UInt8(127))
    assert_equal(scales, [UInt32(0x3F800000), UInt32(0)])
