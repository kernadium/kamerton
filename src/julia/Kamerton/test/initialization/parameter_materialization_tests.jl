@testset "Should atomically publish the complete parameter generation when every value is valid" begin
    # Given: the canonical tiny biased configuration and its protected production bits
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
        "input_projection.weight" => UInt32[0xbe9e2d6b],
        "blocks.00000000.normalization_scale" => UInt32[0x3f800000],
        "blocks.00000000.up_projection.weight" => UInt32[0xbf219f10],
        "blocks.00000000.gate_projection.weight" => UInt32[0x3f986b26],
        "blocks.00000000.down_projection.weight" => UInt32[0xbeab1eab],
        "final_normalization.normalization_scale" => UInt32[0x3f800000],
        "output_projection.weight" => UInt32[0x3f7ac237],
        "output_projection.bias" => UInt32[0x00000000],
    )
    expected_names = [
        "input_projection.weight",
        "blocks.00000000.normalization_scale",
        "blocks.00000000.up_projection.weight",
        "blocks.00000000.gate_projection.weight",
        "blocks.00000000.down_projection.weight",
        "final_normalization.normalization_scale",
        "output_projection.weight",
        "output_projection.bias",
    ]

    # When: every parameter is privately materialized before registry publication
    registry = initialize_parameters(model, test_initialization_input(0))
    observed = Dict(
        entry.descriptor.name.canonical_name =>
            reinterpret(UInt32, parameter_values(entry)) for entry in registry
    )

    # Then: order, complete payloads, and the cross-language byte identity are exact
    @test [entry.descriptor.name.canonical_name for entry in registry] == expected_names
    @test observed == expected
    @test registry.parameter_generation_id.value ==
          "b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab"
    @test registry.model_configuration === model
end

@testset "Should equal every per-element value when a complete generation is initialized [$case_id]" for (
    case_id,
    seed,
    model,
) in (
    (
        "biased-two-blocks",
        0,
        ModelConfiguration(
            input_width = 3,
            model_width = 5,
            intermediate_width = 7,
            block_count = 2,
            output_width = 2,
            output_bias = true,
            rms_epsilon = 1.0e-6,
        ),
    ),
    (
        "biasless-benchmark-seed",
        0x123,
        ModelConfiguration(
            input_width = 4,
            model_width = 6,
            intermediate_width = 9,
            block_count = 3,
            output_width = 1,
            output_bias = false,
            rms_epsilon = 1.0e-6,
        ),
    ),
)
    # Given: a configuration with every parameter kind and the retained per-element doorway
    input = test_initialization_input(seed)
    expected = Dict(
        descriptor.name.canonical_name => UInt32[
            reinterpret(
                UInt32,
                parameter_initialization_value(model, input, descriptor, index),
            ) for index = 0:(descriptor.shape.checked_element_count-1)
        ] for descriptor in plan_parameter_shapes(model)
    )

    # When: the whole-tensor route materializes the complete generation
    registry = initialize_parameters(model, input)

    # Then: every tensor's bits equal the per-element values in row-major order
    @test Dict(
        entry.descriptor.name.canonical_name =>
            reinterpret(UInt32, parameter_values(entry)) for entry in registry
    ) == expected
end

@testset "Should preserve shared bytes when positive-zero output bias is enabled" begin
    # Given: otherwise identical one-element configurations with bias off and on
    configuration =
        output_bias -> ModelConfiguration(
            input_width = 1,
            model_width = 1,
            intermediate_width = 1,
            block_count = 1,
            output_width = 1,
            output_bias = output_bias,
            rms_epsilon = 1.0e-6,
        )

    # When: independent complete generations are materialized
    biasless = initialize_parameters(configuration(false), test_initialization_input(0))
    biased = initialize_parameters(configuration(true), test_initialization_input(0))

    # Then: the added deterministic entry consumes no tuple and changes no shared byte
    for entry in biasless
        name = entry.descriptor.name.canonical_name
        @test reinterpret(UInt32, parameter_values(biased, name)) ==
              reinterpret(UInt32, parameter_values(entry))
    end
    @test reinterpret(UInt32, parameter_values(biased, "output_projection.bias")) ==
          UInt32[0]
end

@testset "Should retain parameter ownership when an accessor result mutates" begin
    # Given: one complete tiny registry and its input-projection payload
    model = ModelConfiguration(
        input_width = 1,
        model_width = 1,
        intermediate_width = 1,
        block_count = 1,
        output_width = 1,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )
    registry = initialize_parameters(model, test_initialization_input(0))
    generation_id = registry.parameter_generation_id
    caller_copy = parameter_values(registry, "input_projection.weight")

    # When: the caller overwrites its returned mutable vector
    caller_copy[1] = Inf32

    # Then: immutable registry bytes and their generation identity remain unchanged
    @test reinterpret(
        UInt32,
        only(parameter_values(registry, "input_projection.weight")),
    ) == 0xbe9e2d6b
    @test registry.parameter_generation_id === generation_id
end

@testset "Should publish nothing when parameter sampling fails late" begin
    # Given: a provider that fails after several privately materialized entries
    model = ModelConfiguration(
        input_width = 1,
        model_width = 1,
        intermediate_width = 1,
        block_count = 1,
        output_width = 1,
        output_bias = true,
        rms_epsilon = 1.0e-6,
    )
    failure = ErrorException("injected late parameter failure")
    calls = Ref(0)
    provider = function (configuration, descriptor, element_index)
        calls[] += 1
        calls[] == 7 && throw(failure)
        return parameter_initialization_value(
            configuration,
            test_initialization_input(0),
            descriptor,
            element_index,
        )
    end
    published = nothing

    # When: initialization reaches the injected output-projection failure
    observed = captured_test_failure() do
        published = Kamerton._initialize_parameters(model, provider)
    end

    # Then: the exact failure escapes and no partial registry is observable
    @test observed === failure
    @test published === nothing
    @test calls[] == 7
end

@testset "Should refuse before sampling when a parameter cannot be represented locally" begin
    # Given: a valid u64 configuration whose first fp32 tensor exceeds local byte indexing
    model = ModelConfiguration(
        input_width = 1_073_741_825,
        model_width = 2_147_483_647,
        intermediate_width = 1,
        block_count = 1,
        output_width = 1,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )
    calls = Ref(0)
    provider = function (_configuration, _descriptor, _element_index)
        calls[] += 1
        return 0.0f0
    end

    # When: the complete plan is resource-admitted before allocation or sampling
    observed = captured_test_failure() do
        Kamerton._initialize_parameters(model, provider)
    end

    # Then: local representability refuses precisely without touching the provider
    @test observed isa ParameterRegistryError
    @test occursin("cannot be represented by this Julia engine", observed.message)
    @test calls[] == 0
end

@testset "Should refuse materialization when parameter products violate the contract" begin
    # Given: one tiny exact model and providers outside the fp32 finite contract
    model = ModelConfiguration(
        input_width = 1,
        model_width = 1,
        intermediate_width = 1,
        block_count = 1,
        output_width = 1,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )

    # When: a widened or nonfinite value reaches private storage
    widened = () -> Kamerton._initialize_parameters(model, (_args...) -> 0.0)
    nonfinite = () -> Kamerton._initialize_parameters(model, (_args...) -> Inf32)

    # Then: neither can become an owned registry generation
    @test_throws ParameterRegistryError widened()
    @test_throws ParameterRegistryError nonfinite()
    @test_throws KeyError initialize_parameters(model, test_initialization_input(0))["blocks.00000001.up_projection.weight"]
end
