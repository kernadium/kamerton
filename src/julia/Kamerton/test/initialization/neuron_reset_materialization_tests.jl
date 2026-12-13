function reset_materialization_model()
    return ModelConfiguration(
        input_width = 2,
        model_width = 2,
        intermediate_width = 3,
        block_count = 1,
        output_width = 2,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )
end

@testset "Should atomically materialize all three protected reset slices when selection is valid" begin
    # Given: the canonical D=2, F=3 block-zero/intermediate-one reset address
    model = reset_materialization_model()
    address = NeuronResetSliceAddress(0, 1, 1)

    # When: the full up row, gate row, and down column are materialized privately
    candidate = materialize_neuron_reset_weight_slices(
        model,
        test_initialization_input(0x0123),
        address,
    )

    # Then: every row-major and strided coordinate matches the protected bits
    @test reinterpret(UInt32, up_projection_row(candidate)) ==
          UInt32[0x3fb9c173, 0xbf931ec2]
    @test reinterpret(UInt32, gate_projection_row(candidate)) ==
          UInt32[0xbe0b5462, 0xbf106cb5]
    @test reinterpret(UInt32, down_projection_column(candidate)) ==
          UInt32[0x3f543aef, 0x3e6e1d75]
    @test candidate.slice_address === address
end

@testset "Should retain reset-slice ownership when accessor results mutate" begin
    # Given: one complete three-slice candidate and caller-owned accessor copies
    candidate = materialize_neuron_reset_weight_slices(
        reset_materialization_model(),
        test_initialization_input(0x0123),
        NeuronResetSliceAddress(0, 1, 1),
    )
    up = up_projection_row(candidate)
    gate = gate_projection_row(candidate)
    down = down_projection_column(candidate)

    # When: the caller overwrites every returned vector
    fill!(up, Inf32)
    fill!(gate, Inf32)
    fill!(down, Inf32)

    # Then: the candidate retains only its immutable privately captured bytes
    @test reinterpret(UInt32, up_projection_row(candidate)) ==
          UInt32[0x3fb9c173, 0xbf931ec2]
    @test reinterpret(UInt32, gate_projection_row(candidate)) ==
          UInt32[0xbe0b5462, 0xbf106cb5]
    @test reinterpret(UInt32, down_projection_column(candidate)) ==
          UInt32[0x3f543aef, 0x3e6e1d75]
end

@testset "Should refuse before sampling when reset selection is invalid [$case_id]" for (
    case_id,
    address,
) in (
    ("negative-block", NeuronResetSliceAddress(-1, 1, 1)),
    ("block-tail", NeuronResetSliceAddress(1, 1, 1)),
    ("negative-intermediate", NeuronResetSliceAddress(0, -1, 1)),
    ("intermediate-tail", NeuronResetSliceAddress(0, 3, 1)),
    ("zero-generation", NeuronResetSliceAddress(0, 1, 0)),
    ("generation-tail", NeuronResetSliceAddress(0, 1, 30_023_998)),
)
    # Given: one address outside its configuration-owned or registered domain
    calls = Ref(0)
    provider = function (_args...)
        calls[] += 1
        return 0.0f0
    end

    # When: complete-slice materialization validates before destination sampling
    materialization =
        () -> Kamerton._materialize_neuron_reset_weight_slices(
            reset_materialization_model(),
            address,
            provider,
        )

    # Then: no slice allocation publishes and the provider remains untouched
    @test_throws RandomInputError materialization()
    @test calls[] == 0
end

@testset "Should publish nothing when the last reset slice fails" begin
    # Given: a provider that fails on the sixth accepted value in the down-column tail
    model = reset_materialization_model()
    address = NeuronResetSliceAddress(0, 1, 1)
    failure = ErrorException("injected late reset failure")
    calls = Ref(0)
    provider = function (configuration, block, intermediate, index, role, generation)
        calls[] += 1
        calls[] == 6 && throw(failure)
        return Kamerton._production_reset_value(
            configuration,
            test_initialization_input(0x0123),
            block,
            intermediate,
            index,
            role,
            generation,
        )
    end
    published = nothing

    # When: private materialization reaches the injected final-value failure
    observed = captured_test_failure() do
        published =
            Kamerton._materialize_neuron_reset_weight_slices(model, address, provider)
    end

    # Then: the exact failure escapes after five values and no candidate publishes
    @test observed === failure
    @test published === nothing
    @test calls[] == 6
end

@testset "Should refuse reset materialization when storage or values violate local ownership" begin
    # Given: a byte extent one fp32 element beyond local contiguous indexing
    unrepresentable_count = UInt64(typemax(Int) ÷ 4) + UInt64(1)

    # When: reset storage and provider products cross their private admission boundary
    resource = captured_test_failure() do
        Kamerton._admit_float32_storage_extent(
            unrepresentable_count,
            "neuron-reset weight slice",
        )
    end
    widened =
        () -> Kamerton._materialize_neuron_reset_weight_slices(
            reset_materialization_model(),
            NeuronResetSliceAddress(0, 1, 1),
            (_args...) -> 0.0,
        )
    nonfinite =
        () -> Kamerton._materialize_neuron_reset_weight_slices(
            reset_materialization_model(),
            NeuronResetSliceAddress(0, 1, 1),
            (_args...) -> Inf32,
        )

    # Then: all three refuse before a partial candidate can cross ownership
    @test resource isa ParameterRegistryError
    @test occursin("cannot be represented by this Julia engine", resource.message)
    @test_throws ParameterRegistryError widened()
    @test_throws ParameterRegistryError nonfinite()
    @test_throws RandomInputError NeuronResetSliceAddress(0, true, 1)
end
