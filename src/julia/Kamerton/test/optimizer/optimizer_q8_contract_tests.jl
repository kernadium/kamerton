@testset "Should authenticate exact dynamic8 maps when OPT-STATE-001 q8 tables are loaded" begin
    # Given: only unsigned code 0 differs from the retained bitsandbytes CPU fp32 payload
    signed, unsigned = Kamerton._q8_codebooks()

    # When: every word is serialized in the protected little-endian payload order
    signed_digest = bytes2hex(sha256(Kamerton._q8_codebook_bytes(signed)))
    unsigned_digest = bytes2hex(sha256(Kamerton._q8_codebook_bytes(unsigned)))

    # Then: full identities, distinct codes, signed zero and the zero-free unsigned map match
    @test signed_digest ==
          "e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c"
    @test unsigned_digest ==
          "284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821"
    @test length(unique(signed)) == 256
    @test length(unique(unsigned)) == 256
    @test all(signed[index] < signed[index+1] for index = 1:255)
    @test all(unsigned[index] < unsigned[index+1] for index = 1:255)
    @test reinterpret(UInt32, signed[1]) == UInt32(0xbf7e3333)
    @test reinterpret(UInt32, signed[128]) == UInt32(0)
    @test reinterpret(UInt32, signed[255]) == UInt32(0x3f7e3333)
    @test reinterpret(UInt32, signed[256]) == UInt32(0x3f800000)
    @test reinterpret(UInt32, unsigned[1]) == UInt32(0x336c3924)
    @test all(>(0.0f0), unsigned)
    @test reinterpret(UInt32, unsigned[255]) == UInt32(0x3f7f199a)
    @test reinterpret(UInt32, unsigned[256]) == UInt32(0x3f800000)
end

@testset "Should preserve producer scales when negative-endpoint state crosses a checkpoint" begin
    # Given: hybrid moments whose signed blocks have only the asymmetric negative endpoint
    record = optimizer_test_record(
        optimizer_variant = :hybrid_blockwise_adamw8bit,
        input_width = 64,
        model_width = 64,
        intermediate_width = 64,
    )
    model = record.model_configuration
    parameters = initialize_parameters(model, test_initialization_input(0))
    candidate = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        model,
        record.optimizer_configuration,
        OptimizerStepRequest(
            parameters,
            optimizer_test_gradients(parameters; value = -0.25f0),
            create_state(record.optimizer_configuration, model, parameters),
            OptimizerFreezeSelection(model),
            Kamerton._OptimizerOnlyContext(),
        ),
    )
    bindings = OptimizerStateBindings(record, candidate.parameter_registry)
    state =
        OptimizerStateAndLedger(candidate.optimizer_state, optimizer_test_ledger(record))
    original = dump_state(bindings, state)

    # When: the authenticated state is loaded and dumped without an intervening update
    restored = load_state(bindings, original)
    replayed = dump_state(bindings, restored)
    first = restored.optimizer_state.parameter_states[1].first_moment
    decoded = Kamerton._decode_q8_block(:first, q8_codes(first)[1:256], q8_scales(first)[1])

    # Then: stored scale exceeds decoded absmax, yet every persisted byte remains exact
    @test all(==(UInt8(0)), q8_codes(first))
    @test maximum(abs, decoded) < q8_scales(first)[1]
    @test replayed.descriptor_storage == original.descriptor_storage
    @test replayed.state_tensorpack_storage == original.state_tensorpack_storage
    @test replayed.neuron_reset_generation_ledger_storage ==
          original.neuron_reset_generation_ledger_storage
end

@testset "Should derive the diagnostic error independently when OPT-STATE-001 changes its table" begin
    # Given: D-KAT-014 has next moments [1, -3, 254 zeros], scale three, and codes 207/0
    positive_entry = reinterpret(Float32, UInt32(0x3eaa0000))
    negative_entry = reinterpret(Float32, UInt32(0xbf7e3333))

    # When: the two nonzero round-trip errors use the retained words and the declared equation
    positive_error = abs(Float64(Float32(3.0f0 * positive_entry)) - 1.0)
    negative_error = abs(Float64(Float32(3.0f0 * negative_entry)) + 3.0)
    normalized_error = ((positive_error + negative_error) / 256.0) / (3.0 + 1.0e-12)

    # Then: the independently evaluated literal equals the current diagnostic known answer
    @test reinterpret(UInt64, normalized_error) == UInt64(0x3f01111555554f14)
end

function optimizer_q8_known_answer_gradients(parameters, pattern, last_value)
    gradients = Dict{String,TensorView}()
    for parameter in parameters
        descriptor = parameter.descriptor
        count = Int(descriptor.shape.checked_element_count)
        values = zeros(Float32, count)
        if descriptor.name.canonical_name == "output_projection.weight"
            values[1:(end-1)] = repeat(pattern, (count - 1) ÷ length(pattern))
            values[end] = last_value
        end
        gradients[descriptor.name.canonical_name] =
            canonical_tensor_view(values, descriptor.shape.dimensions)
    end
    return Kamerton.GradientRegistry(parameters, gradients, Val(:owned))
end

@testset "Should match current partial-block KATs when two hybrid updates execute" begin
    # Given: the canonical reference's retained independent 4097-element two-step fixture
    # Source: canonical-reference/tests/optimizer_update/test_optimizer_hybrid_known_answers.py.
    record = optimizer_test_record(
        optimizer_variant = :hybrid_blockwise_adamw8bit,
        input_width = 241,
        model_width = 17,
        intermediate_width = 241,
        output_width = 241,
    )
    model = record.model_configuration
    configuration = record.optimizer_configuration
    parameters = Kamerton._parameter_registry_from_values(
        model,
        [
            fill(
                descriptor.name.canonical_name == "output_projection.weight" ? 1.0f0 :
                0.0f0,
                Int(descriptor.shape.checked_element_count),
            ) for descriptor in plan_parameter_shapes(model)
        ],
    )
    first_pattern = Float32[
        0.5,
        -0.25,
        0.125,
        -0.0625,
        0.75,
        -1.0,
        0.03125,
        -0.015625,
        0.0,
        -0.0,
        0.3,
        -0.7,
        1.0e-4,
        -1.0e-4,
        0.9,
        -0.9,
    ]
    second_pattern = Float32[
        -0.125,
        0.75,
        -0.5,
        0.25,
        -0.875,
        0.625,
        -0.03125,
        0.015625,
        0.0625,
        -0.0625,
        -0.2,
        0.4,
        -2.0e-4,
        3.0e-4,
        -0.6,
        0.8,
    ]
    freeze = OptimizerFreezeSelection(model)

    # When: stored q8 from the first update feeds the second update before re-encoding
    first = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        model,
        configuration,
        OptimizerStepRequest(
            parameters,
            optimizer_q8_known_answer_gradients(parameters, first_pattern, -0.333f0),
            create_state(configuration, model, parameters),
            freeze,
            Kamerton._OptimizerOnlyContext(),
        ),
    )
    second = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        model,
        configuration,
        OptimizerStepRequest(
            first.parameter_registry,
            optimizer_q8_known_answer_gradients(
                first.parameter_registry,
                second_pattern,
                0.222f0,
            ),
            first.optimizer_state,
            freeze,
            Kamerton._OptimizerOnlyContext(),
        ),
    )

    # Then: all six independently retained parameter/moment payload identities match exactly
    output_index = findfirst(
        entry -> entry.descriptor.name.canonical_name == "output_projection.weight",
        parameters,
    )
    @test output_index !== nothing
    moments = second.optimizer_state.parameter_states[output_index]
    @test bytes2hex(
        sha256(codeunits(first.parameter_registry[output_index].value_storage)),
    ) == "6248ba233de3c13bf02e5e17a5f6d0591dadc0f23eee4f7e2a7c02b900dd2b55"
    @test bytes2hex(
        sha256(codeunits(second.parameter_registry[output_index].value_storage)),
    ) == "fbc233a6183e2d8efb4ea172232b473e90d32aadc7ca2d1dc4d072e97f5fbfa3"
    @test bytes2hex(sha256(codeunits(moments.first_moment.code_storage))) ==
          "766c0f1efca31e59a9e45dc6f082ae51c807aacaae39c7d5d46292e4f1f7c428"
    @test bytes2hex(sha256(codeunits(moments.first_moment.scale_storage))) ==
          "689b6d97289c973d1da4c57752748b216d108442d065fcae6a90ac70253df442"
    @test bytes2hex(sha256(codeunits(moments.second_moment.code_storage))) ==
          "acabae5358b99e03ede913fa7967d32313ad53403f448e2c4f58f64ffaa98202"
    @test bytes2hex(sha256(codeunits(moments.second_moment.scale_storage))) ==
          "f809feb34de6f9da1d1f52d9fe1ffb7032290a9d2677420e8763905ccfe948c4"
end

@testset "Should emit protected scale-one codes when $kind moments are encoded" for (
    kind,
    values,
    expected_codes,
) in (
    (
        :first,
        Float32[-1, -0.5, -0.1, -0.01, -0.0001, -0.0, 0, 0.0001, 0.01, 0.1, 0.5, 1],
        UInt8[0, 35, 64, 96, 120, 127, 127, 134, 158, 190, 219, 255],
    ),
    (
        :second,
        Float32[0, 0.00000001, 0.000001, 0.0001, 0.01, 0.1, 0.5, 1],
        UInt8[0, 0, 2, 14, 62, 126, 183, 255],
    ),
)
    # Given: the exact known_codes_at_scale_one rows from OPT-STATE-001
    expected_scale_bits = UInt32(0x3f800000)

    # When: the engine codec normalizes and chooses the nearest retained table entries
    codes, scale = Kamerton._encode_q8_block(kind, values)

    # Then: every protected code and the original absmax scale match exactly
    @test codes == expected_codes
    @test reinterpret(UInt32, scale) == expected_scale_bits
end

@testset "Should use the sole zero code when a $kind block contains both zero signs" for (
    kind,
    expected_code,
) in (
    (:first, UInt8(127)),
    (:second, UInt8(0)),
)
    # Given: a partial block whose two inputs differ only by their IEEE zero sign
    values = Float32[-0.0, 0.0]

    # When: that block is encoded and decoded under the current format
    codes, scale = Kamerton._encode_q8_block(kind, values)
    decoded = Kamerton._decode_q8_block(kind, codes, scale)

    # Then: storage has the canonical kind-specific code and only positive zero images
    @test codes == fill(expected_code, 2)
    @test reinterpret(UInt32, scale) == UInt32(0)
    @test reinterpret(UInt32, decoded) == zeros(UInt32, 2)
end

@testset "Should choose the lower code when a retained dynamic8 midpoint is exact" begin
    # Given: adjacent signed entries whose midpoint is itself exactly representable in fp32
    signed = Kamerton._q8_codebooks()[1]
    midpoint = (Float64(signed[2]) + Float64(signed[3])) / 2.0
    normalized = Float32(midpoint)

    # When: binary64 distances from that exact fp32 input tie
    code = Kamerton._nearest_q8_code(normalized, signed)

    # Then: the lower numeric code wins without a private zero-sign or endpoint correction
    @test Float64(normalized) == midpoint
    @test abs(Float64(signed[2]) - midpoint) == abs(Float64(signed[3]) - midpoint)
    @test code == UInt8(1)
end

@testset "Should retain original absmax when the negative dynamic8 endpoint is lossy" begin
    # Given: a negative-only partial block with original scale exactly two
    values = Float32[-2.0, -0.0, 0.0]

    # When: signed code zero decodes below the original absolute maximum
    codes, scale = Kamerton._encode_q8_block(:first, values)
    decoded = Kamerton._decode_q8_block(:first, codes, scale)

    # Then: neither encoding nor validation rescales to force the negative endpoint to minus two
    @test codes == UInt8[0, 127, 127]
    @test reinterpret(UInt32, scale) == UInt32(0x40000000)
    @test reinterpret(UInt32, decoded) == UInt32[0xbffe3333, 0, 0]
    @test Kamerton._validate_q8_block(:first, codes, scale) === nothing
end

@testset "Should reject noncanonical zero-scale code 128 when signed state is decoded" begin
    # Given: positive-zero scale with an invalid signed zero code
    codes = UInt8[128]

    # When: persisted block validity is checked before decoding
    failure = captured_test_failure(() -> Kamerton._decode_q8_block(:first, codes, 0.0f0))

    # Then: the decoder rejects the invalid zero code rather than translating it
    @test failure isa OptimizerError
    @test failure.code === :state_representation_mismatch
end
