"""BDD coverage for shape-sized state_tensorpack resource budgets and extent refusals."""

from std.collections import List
from std.testing import TestSuite, assert_equal
from kamerton_mojo.configuration import (
    ModelConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.optimizer import (
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
    OptimizerParameterSource,
    OptimizerState,
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateError,
    create_state,
    dump_state,
    load_state,
)
from kamerton_mojo.optimizer.state_support.state_compatibility import (
    _OptimizerStateCompatibility,
    _derive_compatibility,
)
from kamerton_mojo.optimizer.state_support.state_dump import _encode_descriptor
from kamerton_mojo.optimizer.state_support.state_factory import _cohort_count
from kamerton_mojo.optimizer.state_support.state_record_admission import (
    _state_resource_budget,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
    _source,
    _source_generation,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _CONFIGURATION_SHA256,
    _INITIALIZATION_SHA256,
    _VALID,
    _fixture,
    _hash,
    _small_model,
)


comptime _SYNTHETIC_GENERATION = (
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
)
comptime _SIXTEEN_MIB = UInt64(16 * 1024 * 1024)


struct _ConstantParameterSource(OptimizerParameterSource):
    var _plan: ParameterShapePlan

    def __init__(out self, model: ModelConfiguration) raises:
        try:
            self._plan = plan_parameter_shapes(model)
        except error:
            raise Error("unexpected_plan_refusal:" + error.identifier())

    def parameter_count(self) raises OptimizerStateError -> UInt64:
        return UInt64(self._plan.descriptor_count())

    def parameter_generation_id(self) raises OptimizerStateError -> String:
        return _SYNTHETIC_GENERATION

    def parameter_name_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> String:
        try:
            return self._plan.descriptor_at(
                Int64(parameter_index)
            ).canonical_name()
        except _:
            raise OptimizerStateError.parameter_plan_mismatch

    def parameter_shape_at(
        self, parameter_index: UInt64
    ) raises OptimizerStateError -> List[UInt64]:
        try:
            return (
                self._plan.descriptor_at(Int64(parameter_index))
                .shape()
                .dimensions()
            )
        except _:
            raise OptimizerStateError.parameter_plan_mismatch

    def parameter_logical_bits_at(
        self, parameter_index: UInt64, logical_index: UInt64
    ) raises OptimizerStateError -> UInt64:
        _ = parameter_index
        _ = logical_index
        return UInt64(0x3DCCCCCD)


def _network_one_model() raises -> ModelConfiguration:
    try:
        return ModelConfiguration(32, 512, 1376, 4, 1, False, 0.000001)
    except error:
        raise Error("unexpected_network_one_refusal:" + error.identifier())


def test_should_roundtrip_state_tensorpack_when_model_exceeds_sixteen_mib() raises:
    # Given: Network-1 hybrid q8 state whose canonical TensorPack exceeds 16 MiB.
    var model = _network_one_model()
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var execution = _execution("bf16")
    var source = _ConstantParameterSource(model)
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except error:
        raise Error("unexpected_plan_refusal:" + error.identifier())
    var expected_file_bytes: UInt64
    var dumped: OptimizerStateArtifactPayloads
    try:
        var budget = _state_resource_budget(
            plan,
            _cohort_count(model),
            configuration.optimizer_variant(),
        )
        expected_file_bytes = budget.maximum_file_bytes
        var state: OptimizerState = create_state(configuration, model, source)
        var ledger = NeuronResetGenerationLedger(
            _INITIALIZATION_SHA256, List[NeuronResetGenerationEntry]()
        )
        var candidate = OptimizerStateAndLedger(state^, ledger^)
        dumped = dump_state(
            configuration,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            candidate,
        )
    except error:
        raise Error("unexpected_large_state_dump_refusal:" + error.identifier())
    var descriptor = dumped.descriptor_bytes()
    var descriptor_sha256 = _hash(descriptor)
    var loaded: OptimizerStateAndLedger
    try:
        loaded = load_state(
            configuration,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            dumped,
            UInt64(len(descriptor)),
            descriptor_sha256,
        )
    except error:
        raise Error("unexpected_large_state_load_refusal:" + error.identifier())
    # When: The dumped state TensorPack extent is compared against 16 MiB and the shape budget.
    var state_bytes = dumped.state_tensorpack_bytes()
    # Then: The artifact exceeds 16 MiB, equals the exact shape budget, and reloads cleanly.
    assert_equal(UInt64(len(state_bytes)) > _SIXTEEN_MIB, True)
    assert_equal(UInt64(len(state_bytes)), expected_file_bytes)
    assert_equal(loaded.parameter_state_count(), UInt64(19))
    assert_equal(loaded.update_count(), UInt64(0))


def test_should_refuse_with_payload_extent_out_of_bounds_when_state_exceeds_shape_budget() raises:
    # Given: An authenticated small-model fixture whose state TensorPack gains one trailing byte.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var execution = _execution("fp32")
    var generation = _source_generation(source)
    var fixture = _fixture(model, "adamw32", generation, _VALID)
    fixture.state_tensorpack_bytes.append(UInt8(0))
    var reencoded_descriptor: List[UInt8]
    try:
        var compatibility: _OptimizerStateCompatibility = _derive_compatibility(
            model, configuration, execution
        )
        reencoded_descriptor = _encode_descriptor(
            _CONFIGURATION_SHA256,
            compatibility,
            "adamw32",
            generation,
            fixture.state_tensorpack_bytes,
            fixture.ledger_bytes,
        )
    except error:
        raise Error(
            "unexpected_descriptor_reencode_refusal:" + error.identifier()
        )
    var descriptor_sha256 = _hash(reencoded_descriptor)
    # When: Load evaluates the oversized state TensorPack against the shape-derived budget.
    var refusal = String("not_refused")
    try:
        var payloads = OptimizerStateArtifactPayloads(
            reencoded_descriptor,
            fixture.state_tensorpack_bytes,
            fixture.ledger_bytes,
        )
        _ = load_state(
            configuration,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            payloads,
            UInt64(len(reencoded_descriptor)),
            descriptor_sha256,
        )
    except error:
        refusal = error.identifier()
    # Then: Load refuses with payload_extent_out_of_bounds before accepting the pack.
    assert_equal(refusal, "payload_extent_out_of_bounds")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
