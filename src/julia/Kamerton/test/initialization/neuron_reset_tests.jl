@testset "Should match protected coordinates when neuron reset addresses are derived [$case_id]" for (
    case_id,
    generation,
    ordinal,
    element_index,
    attempt,
    expected,
) in (
    ("up-row", 1, 1, 2, 0, NormalAddress(0x4000000000000080, 2, 0, 1)),
    ("gate-row", 1, 2, 2, 0, NormalAddress(0x4000000000000100, 2, 0, 1)),
    ("down-column", 1, 3, 1, 0, NormalAddress(0x4000000000000180, 1, 0, 1)),
    ("second-pair", 1, 1, 2, 1, NormalAddress(0x4000000000000080, 2, 2, 3)),
    ("next-stream", 1, 1, 2, 2, NormalAddress(0x4000000000000081, 2, 0, 1)),
    ("next-generation", 2, 1, 2, 0, NormalAddress(0x40000008f0d18180, 2, 0, 1)),
    (
        "terminal",
        30_023_997,
        300_000_000,
        4_611_686_014_132_420_608,
        255,
        NormalAddress(0x4ffffffd2d8cbc7f, 4_611_686_014_132_420_608, 2, 3),
    ),
)
    # Given: one retained reset generation, matrix, element, and sampler coordinate

    # When: checked generation-stride arithmetic derives the reset address
    observed = neuron_reset_normal_address(
        neuron_reset_generation = generation,
        random_matrix_ordinal = ordinal,
        element_index = element_index,
        sampler_attempt = attempt,
    )

    # Then: stream, counter, and lanes equal the protected PRNG-001 KAT
    @test observed == expected
end

@testset "Should refuse a widened coordinate when a neuron reset address is derived [$case_id]" for (
    case_id,
    generation,
    ordinal,
    element_index,
    attempt,
) in (
    ("zero-generation", 0, 1, 0, 0),
    ("generation-tail", 30_023_998, 1, 0, 0),
    ("zero-ordinal", 1, 0, 0, 0),
    ("ordinal-tail", 1, 300_000_001, 0, 0),
    ("element-tail", 1, 1, 4_611_686_014_132_420_609, 0),
    ("attempt-tail", 1, 1, 0, 256),
)
    # Given: one adjacent mutation outside the complete reset domain

    # When: the address is derived
    derivation =
        () -> neuron_reset_normal_address(
            neuron_reset_generation = generation,
            random_matrix_ordinal = ordinal,
            element_index = element_index,
            sampler_attempt = attempt,
        )

    # Then: no partial address is returned
    @test_throws RandomInputError derivation()
end

@testset "Should match canonical slices when neuron reset values are materialized" begin
    # Given: the protected D=2, F=3 block-zero/intermediate-one reset selection
    model = ModelConfiguration(
        input_width = 2,
        model_width = 2,
        intermediate_width = 3,
        block_count = 1,
        output_width = 2,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )
    expected = Dict(
        :block_up_projection_weight => UInt32[0x3fb9c173, 0xbf931ec2],
        :block_gate_projection_weight => UInt32[0xbe0b5462, 0xbf106cb5],
        :block_down_projection_weight => UInt32[0x3f543aef, 0x3e6e1d75],
    )

    # When: every selected row or column element is independently materialized
    observed = Dict(
        role => UInt32[
            reinterpret(
                UInt32,
                neuron_reset_value(
                    model,
                    test_initialization_input(0x0123);
                    block_number = 0,
                    intermediate_index = 1,
                    model_index = model_index,
                    matrix_role = role,
                    neuron_reset_generation = 1,
                ),
            ) for model_index = 0:1
        ] for role in keys(expected)
    )

    # Then: up and gate row indices and down column strides match canonical bits
    @test observed == expected
end

@testset "Should refuse invalid selection when a neuron reset value is requested [$case_id]" for (
    case_id,
    block_number,
    intermediate_index,
    model_index,
    matrix_role,
    generation,
) in (
    ("block-tail", 1, 0, 0, :block_up_projection_weight, 1),
    ("intermediate-tail", 0, 3, 0, :block_up_projection_weight, 1),
    ("model-tail", 0, 0, 2, :block_up_projection_weight, 1),
    ("wrong-role", 0, 0, 0, :input_projection_weight, 1),
    ("zero-generation", 0, 0, 0, :block_up_projection_weight, 0),
)
    # Given: one coordinate outside the selected three-slice reset surface
    model = ModelConfiguration(
        input_width = 2,
        model_width = 2,
        intermediate_width = 3,
        block_count = 1,
        output_width = 2,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )

    # When: reset materialization validates the complete element coordinate
    materialization =
        () -> neuron_reset_value(
            model,
            test_initialization_input(0x0123);
            block_number = block_number,
            intermediate_index = intermediate_index,
            model_index = model_index,
            matrix_role = matrix_role,
            neuron_reset_generation = generation,
        )

    # Then: the invalid request refuses before publishing a value
    @test_throws RandomInputError materialization()
end
