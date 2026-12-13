"""Runtime BDD tests for atomic engine parameter initialization."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
)
from kamerton_mojo.engine import (
    initialize,
    InitializedEngine,
    ParameterInitializationError,
)
from tests.tensor_view_support import _assert_bits


def _model(
    output_bias: Bool,
    input_width: Int64 = 1,
    model_width: Int64 = 1,
    intermediate_width: Int64 = 1,
) raises -> ModelConfiguration:
    try:
        return ModelConfiguration(
            input_width,
            model_width,
            intermediate_width,
            1,
            1,
            output_bias,
            0.000001,
        )
    except error:
        raise Error("unexpected_model_refusal:" + error.identifier())


def _initialize(
    model: ModelConfiguration, parameter_seed: UInt64 = 0
) raises -> InitializedEngine:
    try:
        return initialize(
            model, AuthenticatedInitializationInput(parameter_seed)
        )
    except error:
        raise Error("unexpected_initialization_refusal:" + error.identifier())


def _parameter_bits(
    engine: InitializedEngine, canonical_name: String
) raises -> List[UInt64]:
    try:
        return engine.find_parameter_storage_bits(canonical_name)
    except error:
        raise Error("unexpected_parameter_refusal:" + error.identifier())


def _parameter_name_at(
    engine: InitializedEngine, logical_index: UInt64
) raises -> String:
    try:
        return engine.parameter_name_at(logical_index)
    except error:
        raise Error("unexpected_parameter_name_refusal:" + error.identifier())


def _parameter_bits_at(
    engine: InitializedEngine, logical_index: UInt64
) raises -> List[UInt64]:
    try:
        return engine.parameter_storage_bits_at(logical_index)
    except error:
        raise Error("unexpected_parameter_access_refusal:" + error.identifier())


def test_should_publish_complete_canonical_generation_when_provider_is_admitted() raises:
    # Given: The canonical tiny biased configuration and retained production KAT.
    var expected_names: List[String] = [
        "input_projection.weight",
        "blocks.00000000.normalization_scale",
        "blocks.00000000.up_projection.weight",
        "blocks.00000000.gate_projection.weight",
        "blocks.00000000.down_projection.weight",
        "final_normalization.normalization_scale",
        "output_projection.weight",
        "output_projection.bias",
    ]
    var expected_bits: List[UInt64] = [
        0xBE9E2D6B,
        0x3F800000,
        0xBF219F10,
        0x3F986B26,
        0xBEAB1EAB,
        0x3F800000,
        0x3F7AC237,
        0x00000000,
    ]
    # When: Engine initialization privately materializes every planned parameter.
    var engine = _initialize(_model(True))
    # Then: Order, bytes, generation identity, and model are exact.
    assert_equal(engine.parameter_count(), UInt64(len(expected_names)))
    for index in range(len(expected_names)):
        assert_equal(
            _parameter_name_at(engine, UInt64(index)), expected_names[index]
        )
        _assert_bits(
            _parameter_bits_at(engine, UInt64(index)), [expected_bits[index]]
        )
    assert_equal(
        engine.parameter_generation_id(),
        "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab",
    )
    assert_equal(engine.model_configuration().output_bias(), True)


def test_should_preserve_shared_bytes_when_positive_zero_bias_is_enabled() raises:
    # Given: Otherwise identical configurations with output bias off and on.
    var biasless = _initialize(_model(False))
    var biased = _initialize(_model(True))
    # When: Every shared entry is read from both independent generations.
    var shared_count = biasless.parameter_count()
    # Then: Bias consumes no tuple and only adds an exact positive-zero entry.
    assert_equal(biased.parameter_count(), shared_count + 1)
    for index in range(Int(shared_count)):
        var name = _parameter_name_at(biasless, UInt64(index))
        _assert_bits(
            _parameter_bits(biasless, name), _parameter_bits(biased, name)
        )
    _assert_bits(_parameter_bits(biased, "output_projection.bias"), [UInt64(0)])


def test_should_retain_owned_storage_when_accessor_copy_is_mutated() raises:
    # Given: An initialized engine and a caller-owned parameter-byte copy.
    var engine = _initialize(_model(False))
    var generation_id = engine.parameter_generation_id()
    var caller_copy = _parameter_bits(engine, "input_projection.weight")
    # When: The caller overwrites its returned mutable list.
    caller_copy[0] = UInt64(0x7F800000)
    # Then: Engine-owned storage and its complete generation identity are unchanged.
    _assert_bits(
        _parameter_bits(engine, "input_projection.weight"),
        [UInt64(0xBE9E2D6B)],
    )
    assert_equal(engine.parameter_generation_id(), generation_id)


def test_should_return_typed_refusal_when_parameter_lookup_is_out_of_range() raises:
    # Given: One complete tiny engine and adjacent invalid lookup coordinates.
    var engine = _initialize(_model(False))
    var invalid_index = engine.parameter_count()
    # When: An absent name and out-of-range index reach the immutable registry.
    var absent_name_refused = False
    var invalid_index_refused = False
    try:
        _ = engine.find_parameter_storage_bits(
            "blocks.00000001.up_projection.weight"
        )
    except error:
        absent_name_refused = (
            error == ParameterInitializationError.parameter_not_found
        )
    try:
        _ = engine.parameter_storage_bits_at(invalid_index)
    except error:
        invalid_index_refused = (
            error == ParameterInitializationError.index_out_of_range
        )
    # Then: Both stable machine-readable refusal identities are exact.
    assert_equal(absent_name_refused, True)
    assert_equal(invalid_index_refused, True)
    assert_equal(
        ParameterInitializationError.parameter_not_found.identifier(),
        "parameter_not_found",
    )
    assert_equal(
        ParameterInitializationError.index_out_of_range.identifier(),
        "index_out_of_range",
    )


def test_should_refuse_before_sampling_or_allocation_when_extent_is_unrepresentable() raises:
    # Given: A valid u64 model whose first fp32 matrix exceeds local byte indexing.
    var model = _model(False, 1073741825, 2147483647, 1)
    # When: The complete shape plan crosses initialization preflight.
    var refused = False
    try:
        _ = initialize(model, AuthenticatedInitializationInput(0))
    except error:
        refused = error == ParameterInitializationError.extent_unrepresentable
    # Then: No parameter allocation or normal conversion precedes the typed refusal.
    assert_equal(refused, True)
    assert_equal(
        ParameterInitializationError.extent_unrepresentable.identifier(),
        "extent_unrepresentable",
    )


def test_should_use_separate_seed_when_model_is_reused_for_initialization() raises:
    # Given: The same model and two already-admitted initialization seed inputs.
    var model = _model(True)
    var seed_zero = _initialize(model, 0)
    var seed_one = _initialize(model, 1)
    # When: The second explicit seed is replayed without changing the model.
    var repeated = _initialize(model, 1)
    # Then: Seed ownership, replay, and deterministic bias/scale bytes remain exact.
    assert_equal(seed_zero.parameter_seed(), UInt64(0))
    assert_equal(seed_one.parameter_seed(), UInt64(1))
    assert_equal(
        seed_zero.parameter_generation_id()
        != seed_one.parameter_generation_id(),
        True,
    )
    assert_equal(
        seed_one.parameter_generation_id(), repeated.parameter_generation_id()
    )
    for index in range(Int(seed_one.parameter_count())):
        _assert_bits(
            _parameter_bits_at(seed_one, UInt64(index)),
            _parameter_bits_at(repeated, UInt64(index)),
        )
    _assert_bits(
        _parameter_bits(seed_one, "output_projection.bias"), [UInt64(0)]
    )
    _assert_bits(
        _parameter_bits(seed_one, "final_normalization.normalization_scale"),
        [UInt64(0x3F800000)],
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
