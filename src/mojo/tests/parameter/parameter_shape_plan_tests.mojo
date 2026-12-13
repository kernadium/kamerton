"""Runtime BDD tests for lazy GRAPH-001 parameter-shape planning."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    ConfigurationError,
    GraphParameterRole,
    ParameterKind,
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    ModelConfiguration,
    plan_parameter_shapes,
)


def _model(
    block_count: Int64,
    output_bias: Bool,
    model_width: Int64 = 5,
    intermediate_width: Int64 = 7,
) raises -> ModelConfiguration:
    try:
        return ModelConfiguration(
            3,
            model_width,
            intermediate_width,
            block_count,
            11,
            output_bias,
            0.000001,
        )
    except error:
        raise Error("unexpected_model_refusal:" + error.identifier())


def _plan_admitted(
    model: ModelConfiguration,
) raises -> ParameterShapePlan:
    try:
        return plan_parameter_shapes(model)
    except error:
        raise Error("unexpected_shape_plan_refusal:" + error.identifier())


def _descriptor_admitted(
    plan: ParameterShapePlan, logical_index: Int64
) raises -> ParameterShapeDescriptor:
    try:
        return plan.descriptor_at(logical_index)
    except error:
        raise Error("unexpected_descriptor_refusal:" + error.identifier())


def _assert_dimensions(
    descriptor: ParameterShapeDescriptor, expected: List[UInt64]
) raises:
    var shape: TensorShape
    try:
        shape = descriptor.shape()
    except error:
        raise Error("unexpected_shape_copy_refusal:" + error.identifier())
    var observed = shape.dimensions()
    assert_equal(len(observed), len(expected))
    for index in range(len(expected)):
        assert_equal(observed[index], expected[index])


def _assert_descriptor(
    plan: ParameterShapePlan,
    index: Int64,
    name: String,
    kind: String,
    graph_role: String,
    block_ordinal: Int32,
) raises:
    var descriptor = _descriptor_admitted(plan, index)
    assert_equal(descriptor.canonical_name(), name)
    assert_equal(descriptor.kind().identifier(), kind)
    assert_equal(descriptor.graph_role().identifier(), graph_role)
    assert_equal(descriptor.has_block_ordinal(), block_ordinal >= 0)
    if block_ordinal >= 0:
        var observed_block_ordinal: Int32
        try:
            observed_block_ordinal = descriptor.block_ordinal()
        except error:
            raise Error(
                "unexpected_block_ordinal_refusal:" + error.identifier()
            )
        assert_equal(observed_block_ordinal, block_ordinal)


def _shape_outcome(dimensions: List[UInt64]) -> String:
    try:
        _ = TensorShape(dimensions)
    except error:
        return error.identifier()
    return "admitted"


def test_should_expose_complete_inventory_when_output_bias_is_enabled() raises:
    # Given: A validated two-block model with the conditional output bias.
    var plan = _plan_admitted(_model(2, True))
    var expected_names: List[String] = [
        "input_projection.weight",
        "blocks.00000000.normalization_scale",
        "blocks.00000000.up_projection.weight",
        "blocks.00000000.gate_projection.weight",
        "blocks.00000000.down_projection.weight",
        "blocks.00000001.normalization_scale",
        "blocks.00000001.up_projection.weight",
        "blocks.00000001.gate_projection.weight",
        "blocks.00000001.down_projection.weight",
        "final_normalization.normalization_scale",
        "output_projection.weight",
        "output_projection.bias",
    ]
    # When: Every lazy descriptor is read in logical order.
    var observed_names = List[String](capacity=len(expected_names))
    for index in range(len(expected_names)):
        observed_names.append(
            _descriptor_admitted(plan, Int64(index)).canonical_name()
        )
    # Then: Exact GRAPH-001 names, metadata, and representative shapes agree.
    assert_equal(plan.descriptor_count(), Int64(12))
    for index in range(len(expected_names)):
        assert_equal(observed_names[index], expected_names[index])
    _assert_descriptor(
        plan,
        0,
        expected_names[0],
        "matrix_weight",
        "input_projection_weight",
        -1,
    )
    _assert_descriptor(
        plan,
        5,
        expected_names[5],
        "normalization_scale",
        "block_normalization_scale",
        1,
    )
    _assert_descriptor(
        plan,
        8,
        expected_names[8],
        "matrix_weight",
        "block_down_projection_weight",
        1,
    )
    _assert_descriptor(
        plan, 11, expected_names[11], "bias", "output_projection_bias", -1
    )
    _assert_dimensions(_descriptor_admitted(plan, 0), [UInt64(5), UInt64(3)])
    _assert_dimensions(_descriptor_admitted(plan, 6), [UInt64(7), UInt64(5)])
    _assert_dimensions(_descriptor_admitted(plan, 8), [UInt64(5), UInt64(7)])
    _assert_dimensions(_descriptor_admitted(plan, 10), [UInt64(11), UInt64(5)])


def test_should_omit_only_output_bias_when_output_bias_is_disabled() raises:
    # Given: Otherwise identical two-block plans with and without output bias.
    var with_bias = _plan_admitted(_model(2, True))
    var without_bias = _plan_admitted(_model(2, False))
    # When: The biasless inventory and the shared biased prefix are inspected.
    var shared_count = without_bias.descriptor_count()
    var last = _descriptor_admitted(without_bias, shared_count - 1)
    # Then: Only the terminal bias descriptor is absent.
    assert_equal(shared_count, Int64(11))
    assert_equal(with_bias.descriptor_count(), shared_count + 1)
    assert_equal(last.canonical_name(), "output_projection.weight")
    for index in range(Int(shared_count)):
        assert_equal(
            _descriptor_admitted(without_bias, Int64(index)).canonical_name(),
            _descriptor_admitted(with_bias, Int64(index)).canonical_name(),
        )


def test_should_resolve_terminal_descriptors_when_block_count_is_maximum() raises:
    # Given: The maximum permitted block count and unit-width block matrices.
    var plan = _plan_admitted(_model(100000000, True, 1, 1))
    # When: Only the terminal block and inventory descriptors are requested.
    var last_block = _descriptor_admitted(plan, 400000000)
    var last = _descriptor_admitted(plan, plan.descriptor_count() - 1)
    # Then: The O(1)-memory plan resolves both maximum indices exactly.
    assert_equal(plan.descriptor_count(), Int64(400000004))
    assert_equal(
        last_block.canonical_name(),
        "blocks.99999999.down_projection.weight",
    )
    assert_equal(last.canonical_name(), "output_projection.bias")


def test_should_refuse_index_when_outside_complete_inventory() raises:
    # Given: A complete one-block plan and the adjacent invalid indices.
    var plan = _plan_admitted(_model(1, False))
    var invalid_indices: List[Int64] = [-1, plan.descriptor_count()]
    var case_ids: List[String] = ["below_inventory", "above_inventory"]
    # When: Each invalid index reaches the lazy descriptor boundary.
    var refusal_count = 0
    for case_index in range(len(invalid_indices)):
        try:
            _ = plan.descriptor_at(invalid_indices[case_index])
        except error:
            refusal_count += 1
            if error != ConfigurationError.semantic:
                raise Error(case_ids[case_index] + ":wrong_error")
    # Then: Both stable cases receive the closed semantic refusal.
    assert_equal(refusal_count, len(invalid_indices))


def test_should_refuse_inconsistent_descriptor_when_metadata_disagrees() raises:
    # Given: A valid fixed name and matrix shape paired with the bias kind.
    var name: ParameterName
    var shape: TensorShape
    try:
        name = ParameterName("input_projection.weight")
        shape = TensorShape([UInt64(5), UInt64(3)])
    except error:
        raise Error("unexpected_value_refusal:" + error.identifier())
    # When: The five-field descriptor relationship is authenticated.
    var refused = False
    try:
        _ = ParameterShapeDescriptor(
            name^,
            shape^,
            ParameterKind.bias,
            GraphParameterRole.input_projection_weight,
            Optional[Int32](),
        )
    except error:
        refused = error == ConfigurationError.semantic
    # Then: Contradictory metadata never becomes configuration truth.
    assert_equal(refused, True)


def test_should_refuse_name_when_parameter_grammar_is_noncanonical() raises:
    # Given: Stable adjacent mutations of the exact GRAPH-001 name grammar.
    var candidates: List[String] = [
        "blocks.0000000.up_projection.weight",
        "blocks.000000000.up_projection.weight",
        "blocks.00000000.output_projection.weight",
        "input_projection.bias",
    ]
    var case_ids: List[String] = [
        "seven_digits",
        "nine_digits",
        "unknown_block_suffix",
        "unknown_fixed_name",
    ]
    # When: Each candidate reaches the strong ParameterName constructor.
    var refusal_count = 0
    for case_index in range(len(candidates)):
        try:
            _ = ParameterName(candidates[case_index])
        except error:
            refusal_count += 1
            if error != ConfigurationError.syntax:
                raise Error(case_ids[case_index] + ":wrong_error")
    # Then: Every noncanonical spelling receives the closed syntax refusal.
    assert_equal(refusal_count, len(candidates))


def test_should_refuse_shape_when_rank_extent_or_product_is_invalid() raises:
    # Given: Rank-nine, zero-extent, and unsigned-product-overflow shapes.
    var rank_nine = List[UInt64](capacity=9)
    for _ in range(9):
        rank_nine.append(1)
    var zero_extent: List[UInt64] = [UInt64(0)]
    var overflowing: List[UInt64] = [UInt64.MAX, UInt64(2)]
    # When: Each adjacent mutation reaches the strong TensorShape constructor.
    var outcomes: List[String] = [
        _shape_outcome(rank_nine),
        _shape_outcome(zero_extent),
        _shape_outcome(overflowing),
    ]
    var case_ids: List[String] = [
        "rank_nine",
        "zero_extent",
        "element_count_overflow",
    ]
    # Then: Every invalid shape receives the closed semantic refusal.
    for case_index in range(len(outcomes)):
        if outcomes[case_index] != "semantic":
            raise Error(case_ids[case_index] + ":" + outcomes[case_index])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
