"""Current optimizer state, reset selection, and authority test fixtures."""

from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from std.collections import List
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)
from kamerton_mojo.runner.snapshot.record_version_context import (
    reset_record_versions,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _uses_blockwise_q8,
)
from tests.optimizer.state.optimizer_state_create_support import _codec_encoded
from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.optimizer import (
    OptimizerMomentKind,
    OptimizerResetAuthorityValues,
    OptimizerResetCoordinate,
    OptimizerResetRequest,
    OptimizerStateAndLedger,
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.state import (
    OptimizerMomentStorage,
    OptimizerMomentStorageKind,
    OptimizerParameterMomentState,
    OptimizerState,
    UpdateCohortAgeState,
)
from kamerton_mojo.optimizer.state_support.state_dump import _encode_ledger
from kamerton_mojo.optimizer.state_support.state_factory import _cohort_count
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from tests.graph.graph_forward_support import _model
from tests.optimizer.state.optimizer_state_create_support import (
    _source_generation,
)


comptime _CONFIGURATION_SHA256 = (
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
)
comptime _INITIALIZATION_SHA256 = (
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
)
comptime _ACTION_SHA256 = (
    "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
)
comptime _NEXT_GENERATION = (
    "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
)
comptime _PRNG_SEMANTICS_ID = ("philox4x32_10_explicit_neuron_reset_v1")
comptime _UNKNOWN_PRNG_TOKEN = (
    "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
)
comptime _FAULT_NONE = UInt8(0)
comptime _FAULT_ROUTE = UInt8(1)
comptime _FAULT_NONFINITE = UInt8(2)
comptime _FAULT_PROVIDER = UInt8(3)


def _reset_versions() raises -> RecordConsumedVersions:
    try:
        return reset_record_versions()
    except _:
        raise Error("reset_test_semantic_context_unavailable")


def _small_model() raises -> ModelConfiguration:
    return _model(
        output_bias=False,
        output_width=1,
        input_width=2,
        model_width=2,
        intermediate_width=3,
    )


def _plan(model: ModelConfiguration) raises -> ParameterShapePlan:
    try:
        return plan_parameter_shapes(model)
    except error:
        raise Error("unexpected_reset_plan_refusal:" + error.identifier())


def _filled(count: UInt64, bits: UInt32) -> List[UInt32]:
    var result = List[UInt32](capacity=Int(count))
    for _ in range(Int(count)):
        result.append(bits)
    return result^


def _current_parameter_states(
    model: ModelConfiguration,
    configuration: OptimizerConfiguration,
) raises -> List[OptimizerParameterMomentState]:
    var plan = _plan(model)
    var states = List[OptimizerParameterMomentState](
        capacity=Int(plan.descriptor_count())
    )
    for index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        var count: UInt64
        try:
            descriptor = plan.descriptor_at(Int64(index))
            count = descriptor.shape().checked_element_count()
        except error:
            raise Error(
                "unexpected_reset_descriptor_refusal:" + error.identifier()
            )
        var first_bits = _filled(count, UInt32(0x3F000000))
        var second_bits = _filled(count, UInt32(0x3E800000))
        var first_codes = List[UInt8]()
        var first_scales = List[UInt32]()
        var first = OptimizerMomentStorage(
            OptimizerMomentStorageKind.fp32,
            OptimizerMomentKind.first,
            first_bits^,
            first_codes^,
            first_scales^,
        )
        var second_codes = List[UInt8]()
        var second_scales = List[UInt32]()
        var second = OptimizerMomentStorage(
            OptimizerMomentStorageKind.fp32,
            OptimizerMomentKind.second,
            second_bits^,
            second_codes^,
            second_scales^,
        )
        var uses_q8: Bool
        try:
            uses_q8 = _uses_blockwise_q8(
                configuration.optimizer_variant(), descriptor
            )
        except _:
            raise Error("unexpected_reset_q8_fixture_refusal")
        if uses_q8:
            first = _codec_encoded(
                _filled(count, UInt32(0x3F000000)), OptimizerMomentKind.first
            )
            second = _codec_encoded(
                _filled(count, UInt32(0x3E800000)), OptimizerMomentKind.second
            )
        states.append(
            OptimizerParameterMomentState(descriptor^, first^, second^)
        )
    return states^


def _current(
    model: ModelConfiguration,
    source: _EngineParameterSource,
    configuration: OptimizerConfiguration,
    ledger_generation: UInt32 = 1,
) raises -> OptimizerStateAndLedger:
    var states = _current_parameter_states(model, configuration)
    var count: UInt64
    try:
        count = _cohort_count(model)
    except error:
        raise Error("unexpected_reset_cohort_refusal:" + error.identifier())
    var first_products = _filled(count, UInt32(0x3F000000))
    var second_products = _filled(count, UInt32(0x3E800000))
    var ages = UpdateCohortAgeState(
        first_products^, second_products^, UInt64(73)
    )
    var state = OptimizerState(
        configuration.optimizer_variant(),
        states^,
        ages^,
        _source_generation(source),
    )
    var entries = List[NeuronResetGenerationEntry]()
    entries.append(
        NeuronResetGenerationEntry(
            _block_number=0,
            _intermediate_index=1,
            _neuron_reset_generation=ledger_generation,
        )
    )
    var ledger = NeuronResetGenerationLedger(_INITIALIZATION_SHA256, entries^)
    return OptimizerStateAndLedger(state^, ledger^)


def _authorities(
    source: _EngineParameterSource,
    ledger_payload: List[UInt8],
    configuration_sha256: String = _CONFIGURATION_SHA256,
) raises -> OptimizerResetAuthorityValues:
    var ledger_sha256: String
    try:
        ledger_sha256 = _hash(ledger_payload)
    except error:
        raise Error(
            "unexpected_reset_ledger_hash_refusal:" + error.identifier()
        )
    return OptimizerResetAuthorityValues(
        "kamerton:configuration:1.0",
        configuration_sha256,
        _source_generation(source),
        "0x0000000000000000",
        ledger_sha256,
        _INITIALIZATION_SHA256,
        _ACTION_SHA256,
        "",
        _PRNG_SEMANTICS_ID,
        _reset_versions(),
    )


def _request(
    model: ModelConfiguration,
    source: _EngineParameterSource,
    current: OptimizerStateAndLedger,
    coordinates: List[OptimizerResetCoordinate],
    configuration_sha256: String = _CONFIGURATION_SHA256,
) raises -> OptimizerResetRequest:
    var ledger_payload: List[UInt8]
    try:
        ledger_payload = _encode_ledger(model, current)
    except error:
        raise Error("unexpected_reset_ledger_refusal:" + error.identifier())
    var authorities = _authorities(source, ledger_payload, configuration_sha256)
    return OptimizerResetRequest(coordinates, ledger_payload, authorities^)


def _coordinate() -> List[OptimizerResetCoordinate]:
    var result = List[OptimizerResetCoordinate]()
    result.append(
        OptimizerResetCoordinate(_block_number=0, _intermediate_index=1)
    )
    return result^
