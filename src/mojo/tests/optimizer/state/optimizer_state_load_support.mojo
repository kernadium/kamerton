"""Authenticated optimizer-state envelope and tensorpack test fixtures."""

from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)

from std.collections import List
from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.optimizer import (
    load_state,
    OptimizerMomentKind,
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    NeuronResetGenerationEntry,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    write_tensor_pack,
)
from tests.graph.graph_forward_support import _model
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.byte_support import _bytes

comptime _VALID = UInt8(0)
comptime _NONFINITE_FIRST_MOMENT = UInt8(1)
comptime _NEGATIVE_SECOND_MOMENT = UInt8(2)
comptime _NEGATIVE_ZERO_COHORT = UInt8(3)
comptime _MISSING_MOMENT = UInt8(4)
comptime _CONFIGURATION_SHA256 = (
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
)
comptime _INITIALIZATION_SHA256 = (
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
)
comptime _OTHER_SHA256 = (
    "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
)


struct _Fixture(Movable):
    var descriptor_bytes: List[UInt8]
    var state_tensorpack_bytes: List[UInt8]
    var ledger_bytes: List[UInt8]
    var descriptor_sha256: String

    def __init__(
        out self,
        var descriptor_bytes: List[UInt8],
        var state_tensorpack_bytes: List[UInt8],
        var ledger_bytes: List[UInt8],
        descriptor_sha256: String,
    ):
        self.descriptor_bytes = descriptor_bytes^
        self.state_tensorpack_bytes = state_tensorpack_bytes^
        self.ledger_bytes = ledger_bytes^
        self.descriptor_sha256 = descriptor_sha256


def _hash(bytes: List[UInt8]) raises -> String:
    try:
        return _sha256_hex(bytes)
    except _:
        raise Error("unexpected_fixture_hash_refusal")


def _data_type(identifier: String) raises -> ElementDataType:
    try:
        return ElementDataType.from_identifier(identifier)
    except error:
        raise Error("unexpected_fixture_dtype_refusal:" + error.identifier())


def _element_count(shape: List[UInt64]) -> UInt64:
    var result = UInt64(1)
    for dimension in shape:
        result *= dimension
    return result


def _u32_payload(shape: List[UInt64], bits: UInt32) -> List[UInt8]:
    var result = List[UInt8](capacity=Int(_element_count(shape) * 4))
    for _ in range(Int(_element_count(shape))):
        result.append(UInt8(bits))
        result.append(UInt8(bits >> UInt32(8)))
        result.append(UInt8(bits >> UInt32(16)))
        result.append(UInt8(bits >> UInt32(24)))
    return result^


def _u64_payload(value: UInt64) -> List[UInt8]:
    var result = List[UInt8](capacity=8)
    for index in range(8):
        result.append(UInt8(value >> UInt64(index * 8)))
    return result^


def _record(
    name: String,
    data_type: ElementDataType,
    shape: List[UInt64],
    payload: List[UInt8],
) raises -> TensorRecord:
    try:
        return TensorRecord(name, data_type, shape, payload)
    except error:
        raise Error("unexpected_fixture_record_refusal:" + error.identifier())


def _append_parameter_moment_records(
    mut records: List[TensorRecord],
    plan: ParameterShapePlan,
    mutation: UInt8,
    fp32: ElementDataType,
) raises:
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        var shape: List[UInt64]
        try:
            descriptor = plan.descriptor_at(Int64(parameter_index))
            shape = descriptor.shape().dimensions()
        except error:
            raise Error(
                "unexpected_fixture_descriptor_refusal:" + error.identifier()
            )
        var first_bits = UInt32(0)
        var second_bits = UInt32(0)
        if parameter_index == 0:
            first_bits = UInt32(0x3F000000)
            second_bits = UInt32(0x3E800000)
            if mutation == _NONFINITE_FIRST_MOMENT:
                first_bits = UInt32(0x7F800000)
            if mutation == _NEGATIVE_SECOND_MOMENT:
                second_bits = UInt32(0xBF000000)
        records.append(
            _record(
                descriptor.canonical_name() + ".first_moment",
                fp32,
                shape,
                _u32_payload(shape, first_bits),
            )
        )
        if not (
            mutation == _MISSING_MOMENT
            and parameter_index == Int(plan.descriptor_count()) - 1
        ):
            records.append(
                _record(
                    descriptor.canonical_name() + ".second_moment",
                    fp32,
                    shape,
                    _u32_payload(shape, second_bits),
                )
            )


def _append_cohort_and_age_records(
    mut records: List[TensorRecord],
    mutation: UInt8,
    fp32: ElementDataType,
    uint64: ElementDataType,
) raises:
    var cohort_shape: List[UInt64] = [UInt64(10)]
    var first_product_bits = UInt32(0x3F000000)
    if mutation == _NEGATIVE_ZERO_COHORT:
        first_product_bits = UInt32(0x80000000)
    records.append(
        _record(
            "optimizer_state.first_beta_product",
            fp32,
            cohort_shape,
            _u32_payload(cohort_shape, first_product_bits),
        )
    )
    records.append(
        _record(
            "optimizer_state.second_beta_product",
            fp32,
            cohort_shape,
            _u32_payload(cohort_shape, UInt32(0x3E800000)),
        )
    )
    var scalar_shape = List[UInt64]()
    records.append(
        _record(
            "optimizer_state.update_count",
            uint64,
            scalar_shape,
            _u64_payload(7),
        )
    )


def _state_tensorpack(
    model: ModelConfiguration, mutation: UInt8
) raises -> List[UInt8]:
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except error:
        raise Error("unexpected_fixture_plan_refusal:" + error.identifier())
    var fp32 = _data_type("fp32")
    var uint64 = _data_type("uint64")
    var records = List[TensorRecord]()
    _append_parameter_moment_records(records, plan, mutation, fp32)
    _append_cohort_and_age_records(records, mutation, fp32, uint64)
    try:
        return write_tensor_pack(
            records,
            ResourceBudget(
                UInt64(16 * 1024 * 1024),
                UInt32(1024),
                UInt64(16 * 1024 * 1024),
            ),
        )
    except error:
        raise Error(
            "unexpected_fixture_tensorpack_refusal:" + error.identifier()
        )


def _ledger_bytes() -> List[UInt8]:
    return _bytes(
        '{"initialization_event_identity_sha256":"'
        + _INITIALIZATION_SHA256
        + '","neuron_reset_generation_entries":[{"block_number":"0",'
        + '"intermediate_index":"2","neuron_reset_generation":3}],'
        + '"schema":"kamerton.neuron-reset-generation-ledger/v1"}'
    )


def _compatibility_bytes(optimizer_variant: String) -> List[UInt8]:
    # Independently assembled OPT-STATE-001 projection for _small_model, not production serialization.
    var codec = (
        "fp32_moment_tensors_v1" if optimizer_variant
        == "adamw32" else "dynamic_blockwise_q8_moment_tensors_v1"
    )
    return _bytes(
        '{"beta_one":0.8999999761581421,"beta_two":0.949999988079071,'
        + '"bias_correction_freeze_reset_semantics_id":"cohort_bias_correction_freeze_reset_v1",'
        + '"master_dtype":"fp32","model_sha256":"f0dc7cc7ebec3fd1c44fe835f0c72b9682ce0c646c7977a154082520304ee0ce",'
        + '"optimizer_algorithm_id":"adamw_with_cohort_products_v1","optimizer_state_codec_id":"'
        + codec
        + '","optimizer_state_encoding_id":"optimizer_state_tensorpack_and_ledger_v1","optimizer_variant":"'
        + optimizer_variant
        + '","parameter_cohort_layout_id":"residual_swiglu_mlp_update_cohorts_v1",'
        + '"parameter_role_assignment_id":"residual_swiglu_mlp_parameter_roles_v1","projection_name":"optimizer_state_compatibility_sha256"}'
    )


def _fixture(
    model: ModelConfiguration,
    optimizer_variant: String,
    parameter_generation_id: String,
    mutation: UInt8 = _VALID,
) raises -> _Fixture:
    var state_bytes = _state_tensorpack(model, mutation)
    var ledger_bytes = _ledger_bytes()
    var state_sha256 = _hash(state_bytes)
    var ledger_sha256 = _hash(ledger_bytes)
    var compatibility = _compatibility_bytes(optimizer_variant)
    var compatibility_sha256 = _hash(compatibility)
    var descriptor_bytes = _bytes(
        '{"configuration_sha256":"'
        + _CONFIGURATION_SHA256
        + '","contract_id":"kamerton:optimizer_state:1.0",'
        + '"neuron_reset_generation_ledger":{"byte_count":"'
        + String(len(ledger_bytes))
        + '","sha256":"'
        + ledger_sha256
        + '"},"optimizer_state_compatibility":'
        + String(from_utf8=compatibility)
        + ',"optimizer_state_compatibility_sha256":"'
        + compatibility_sha256
        + '","optimizer_variant":"'
        + optimizer_variant
        + '","parameter_generation_id":"'
        + parameter_generation_id
        + '","state_tensorpack":{"byte_count":"'
        + String(len(state_bytes))
        + '","sha256":"'
        + state_sha256
        + '"}}'
    )
    var descriptor_sha256 = _hash(descriptor_bytes)
    return _Fixture(
        descriptor_bytes^,
        state_bytes^,
        ledger_bytes^,
        descriptor_sha256,
    )


def _payloads(fixture: _Fixture) raises -> OptimizerStateArtifactPayloads:
    try:
        return OptimizerStateArtifactPayloads(
            fixture.descriptor_bytes,
            fixture.state_tensorpack_bytes,
            fixture.ledger_bytes,
        )
    except error:
        raise Error("unexpected_fixture_payload_refusal:" + error.identifier())


def _refusal(
    configuration: OptimizerConfiguration,
    model: ModelConfiguration,
    source: _EngineParameterSource,
    fixture: _Fixture,
    descriptor_byte_count: UInt64,
    descriptor_sha256: String,
) raises -> String:
    var payloads = _payloads(fixture)
    var execution = _execution("fp32")
    try:
        _ = load_state(
            configuration,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            payloads,
            descriptor_byte_count,
            descriptor_sha256,
        )
    except error:
        return error.identifier()
    return "not_refused"


def _small_model() raises -> ModelConfiguration:
    return _model(
        output_bias=False,
        output_width=1,
        input_width=2,
        model_width=2,
        intermediate_width=3,
    )


def _ledger_entry(
    candidate: OptimizerStateAndLedger, index: UInt64
) raises -> NeuronResetGenerationEntry:
    try:
        return candidate.ledger_entry_at(index)
    except error:
        raise Error("unexpected_ledger_entry_refusal:" + error.identifier())


def _moment_bits(
    candidate: OptimizerStateAndLedger,
    parameter_index: UInt64,
    moment_kind: OptimizerMomentKind,
) raises -> List[UInt32]:
    try:
        return candidate.moment_fp32_bits_at(parameter_index, moment_kind)
    except error:
        raise Error("unexpected_loaded_moment_refusal:" + error.identifier())
