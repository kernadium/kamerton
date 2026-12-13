@testset "Should round retained bits when an inverse square root is evaluated [$case_id]" for (
    case_id,
    positive_integer,
    expected_bits,
) in (
    ("one", 1, 0x3f800000),
    ("two", 2, 0x3f3504f3),
    ("three", 3, 0x3f13cd3a),
    ("seven", 7, 0x3ec1848f),
    ("five-hundred-twelve", 512, 0x3d3504f3),
    ("one-hundred-million", 100_000_000, 0x38d1b717),
    ("maximum-int32", typemax(Int32), 0x37b504f3),
)
    # Given: one bounded positive integer and its independent binary32 oracle row

    # When: exact integer midpoint comparison rounds its inverse square root
    observed = inverse_square_root32(positive_integer)

    # Then: the direct RNE result matches the retained bits
    @test reinterpret(UInt32, observed) == expected_bits
end

@testset "Should round retained bits when positive normal scales are multiplied [$case_id]" for (
    case_id,
    left_bits,
    right_bits,
    expected_bits,
) in (
    ("small-product", 0x3d3504f3, 0x3eb504f3, 0x3c7fffff),
    ("half-scale", 0x3cb504f3, 0x3f000000, 0x3c3504f3),
    ("tiny-product", 0x37b504f3, 0x37b504f3, 0x2fffffff),
    ("normal-product", 0x3f3504f3, 0x3ee4f92e, 0x3ea1e89b),
    ("upper-midpoint", 0x3f800002, 0x3fa00000, 0x3fa00002),
    ("lower-midpoint", 0x3f800001, 0x3fc00000, 0x3fc00002),
)
    # Given: two positive normal factors represented by exact binary32 bits
    left = reinterpret(Float32, UInt32(left_bits))
    right = reinterpret(Float32, UInt32(right_bits))

    # When: their significands are multiplied and rounded once
    observed = multiply_positive_normal32(left, right)

    # Then: midpoint parity and binade carry agree with the retained result
    @test reinterpret(UInt32, observed) == expected_bits
end

@testset "Should refuse an invalid factor when parameter scale arithmetic executes [$case_id]" for (
    case_id,
    construction,
) in (
    ("zero-inverse-root", () -> inverse_square_root32(0)),
    ("boolean-inverse-root", () -> inverse_square_root32(true)),
    ("fp64-factor", () -> multiply_positive_normal32(1.0, 1.0f0)),
    ("zero-factor", () -> multiply_positive_normal32(0.0f0, 1.0f0)),
    (
        "subnormal-factor",
        () -> multiply_positive_normal32(1.0f0, reinterpret(Float32, 0x00000001)),
    ),
    ("nonfinite-factor", () -> multiply_positive_normal32(1.0f0, Inf32)),
)
    # Given: one value outside the exact positive integer or normal binary32 domains

    # When: scale arithmetic validates before computing a result

    # Then: invalid factors cannot enter initialization
    @test_throws RandomInputError construction()
end

@testset "Should assign frozen ordinals when configuration matrices are addressed" begin
    # Given: a two-block plan with its complete random-matrix inventory
    model = ModelConfiguration(
        input_width = 3,
        model_width = 5,
        intermediate_width = 7,
        block_count = 2,
        output_width = 11,
        output_bias = true,
        rms_epsilon = 1.0e-6,
    )
    expected = Dict(
        "input_projection.weight" => 0,
        "blocks.00000000.up_projection.weight" => 1,
        "blocks.00000000.gate_projection.weight" => 2,
        "blocks.00000000.down_projection.weight" => 3,
        "blocks.00000001.up_projection.weight" => 4,
        "blocks.00000001.gate_projection.weight" => 5,
        "blocks.00000001.down_projection.weight" => 6,
        "output_projection.weight" => 7,
    )

    # When: every random descriptor resolves through configuration ownership
    observed = Dict(
        descriptor.name.canonical_name => parameter_matrix_ordinal(model, descriptor)
        for
        descriptor in plan_parameter_shapes(model) if descriptor.kind === :matrix_weight
    )

    # Then: ordinals are independent of deterministic tensors and output bias
    @test observed == expected
end

@testset "Should match canonical bits when individual parameters are initialized" begin
    # Given: the canonical tiny configuration and expected complete element map
    model = ModelConfiguration(
        input_width = 1,
        model_width = 1,
        intermediate_width = 1,
        block_count = 1,
        output_width = 1,
        output_bias = true,
        rms_epsilon = 1.0e-6,
    )
    expected = Dict(
        "input_projection.weight" => 0xbe9e2d6b,
        "blocks.00000000.normalization_scale" => 0x3f800000,
        "blocks.00000000.up_projection.weight" => 0xbf219f10,
        "blocks.00000000.gate_projection.weight" => 0x3f986b26,
        "blocks.00000000.down_projection.weight" => 0xbeab1eab,
        "final_normalization.normalization_scale" => 0x3f800000,
        "output_projection.weight" => 0x3f7ac237,
        "output_projection.bias" => 0x00000000,
    )

    # When: each descriptor materializes its zero-based row-major element
    observed = Dict(
        descriptor.name.canonical_name => reinterpret(
            UInt32,
            parameter_initialization_value(
                model,
                test_initialization_input(0),
                descriptor,
                0,
            ),
        ) for descriptor in plan_parameter_shapes(model)
    )

    # Then: random matrices, positive-one scales, and positive-zero bias are exact
    @test observed == expected
end

@testset "Should preserve row-major order when a parameter matrix is initialized" begin
    # Given: one asymmetric multi-row and multi-column input projection
    model = ModelConfiguration(
        input_width = 2,
        model_width = 3,
        intermediate_width = 2,
        block_count = 1,
        output_width = 2,
        output_bias = true,
        rms_epsilon = 1.0e-6,
    )
    descriptor = first(plan_parameter_shapes(model))

    scale = parameter_initialization_scale(model, descriptor)

    # When: logical elements are addressed in zero-based row-major order
    observed = UInt32[
        reinterpret(
            UInt32,
            parameter_initialization_value(
                model,
                test_initialization_input(0),
                descriptor,
                index,
            ),
        ) for index = 0:5
    ]
    expected = UInt32[
        reinterpret(
            UInt32,
            Float32(
                normal_conversion(
                    key = UInt64(0),
                    random_matrix_ordinal = 0,
                    element_index = index,
                ) * scale,
            ),
        ) for index = 0:5
    ]

    # Then: descriptor materialization consumes the same ordered element coordinates
    @test observed == expected
    @test observed != reverse(observed)
end

@testset "Should refuse foreign state when parameter initialization is requested" begin
    # Given: same-role descriptors from configurations with different dimensions
    target = ModelConfiguration(
        input_width = 2,
        model_width = 3,
        intermediate_width = 2,
        block_count = 1,
        output_width = 2,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )
    foreign = ModelConfiguration(
        input_width = 2,
        model_width = 4,
        intermediate_width = 2,
        block_count = 1,
        output_width = 2,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )
    foreign_descriptor = first(plan_parameter_shapes(foreign))
    local_descriptor = first(plan_parameter_shapes(target))

    # When: ownership and element bounds are independently violated
    foreign_initialization =
        () -> parameter_initialization_value(
            target,
            test_initialization_input(0),
            foreign_descriptor,
            0,
        )
    outside_initialization =
        () -> parameter_initialization_value(
            target,
            test_initialization_input(0),
            local_descriptor,
            6,
        )

    # Then: neither foreign shape nor one-past-end index consumes a random tuple
    @test_throws RandomInputError foreign_initialization()
    @test_throws RandomInputError outside_initialization()
end
