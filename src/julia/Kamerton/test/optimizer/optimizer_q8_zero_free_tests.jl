@testset "Should retain unsigned code-zero semantics when scale is [$case_id]" for (
    case_id,
    scale_bits,
    expected_bits,
) in (
    ("one", UInt32(0x3f800000), UInt32[0x336c3924, 0x34ae7baa, 0x3f800000]),
    ("smallest-normal", UInt32(0x00800000), UInt32[0, 3, 0x00800000]),
    ("smallest-subnormal", UInt32(1), UInt32[0, 0, 1]),
)
    # Given: an endpoint-bearing block, including code zero at a positive scale.
    scale = reinterpret(Float32, scale_bits)
    codes = UInt8[0, 1, 255]
    # When: shared decode multiplies by one binary32 scale.
    shared = Kamerton._decode_q8_block(:second, codes, scale)
    storage = Kamerton._q8_storage(:second, codes, Float32[scale])
    diagnostic = Kamerton._tolerance_moment_values(storage)
    # Then: a positive entry is not mistaken for a guaranteed positive decoded value.
    @test reinterpret(UInt32, shared) == expected_bits
    @test eltype(q8_scales(storage)) === Float32
    @test reinterpret(UInt32, q8_scales(storage)) == UInt32[scale_bits]
    @test eltype(diagnostic) === Float64
    @test reinterpret(UInt64, diagnostic) == reinterpret(UInt64, Float64.(shared))
end

@testset "Should preserve scale-only zero decisions when unsigned values are [$case_id]" for (
    case_id,
    values,
    expected_codes,
    expected_scale_bits,
) in (
    ("zero-signs", Float32[-0.0, 0.0], UInt8[0, 0], UInt32(0)),
    ("positive-block-zero", Float32[0, 1], UInt8[0, 255], UInt32(0x3f800000)),
    (
        "tiny-normal-block-zero",
        Float32[0, reinterpret(Float32, UInt32(0x00800000))],
        UInt8[0, 255],
        UInt32(0x00800000),
    ),
    (
        "subnormal-block-zero",
        Float32[0, reinterpret(Float32, UInt32(1))],
        UInt8[0, 255],
        UInt32(1),
    ),
)
    # Given: the actual positive-minimum table and no reference to any table entry as zero.
    # When: shared encode processes a full or partial all-zero/positive-scale block.
    codes, scale = Kamerton._encode_q8_block(:second, values)
    # Then: exact +0, tiny normals and subnormals remain distinct scale decisions.
    @test codes == expected_codes
    @test reinterpret(UInt32, scale) == expected_scale_bits
end

@testset "Should bind the changed unsigned payload when code zero becomes positive" begin
    # Given: both authenticated maps and the nearest representable inputs around the new boundary.
    signed, unsigned = Kamerton._q8_codebooks()
    midpoint = (Float64(unsigned[1]) + Float64(unsigned[2])) / 2
    below = Float32(midpoint)
    above = nextfloat(below)
    altered = collect(unsigned)
    altered[1] = 0.0f0
    # When: nearest-code selection and full-payload authentication inspect these inputs.
    failure =
        captured_test_failure(() -> Kamerton._authenticate_q8_codebooks(signed, altered))
    # Then: the nonrepresentable midpoint straddles codes 0/1; old zero is rejected, not patched.
    @test Float64(below) < midpoint < Float64(above)
    @test Kamerton._nearest_q8_code(below, unsigned) == UInt8(0)
    @test Kamerton._nearest_q8_code(above, unsigned) == UInt8(1)
    @test all(>(0.0f0), unsigned)
    @test failure isa OptimizerError
    @test failure.code === :q8_codebook_authentication_failed
end

function q8_zero_free_positive_state(record, parameters)
    fresh =
        create_state(record.optimizer_configuration, record.model_configuration, parameters)
    moments = map(fresh.parameter_states) do state
        state.second_moment isa BlockwiseQ8MomentStorage || return state
        codes = q8_codes(state.second_moment)
        codes[256:256:end] .= UInt8(255)
        scales = ones(Float32, length(q8_scales(state.second_moment)))
        return Kamerton.OptimizerParameterMomentState(
            state.descriptor,
            state.first_moment,
            Kamerton._q8_storage(:second, codes, scales),
        )
    end
    return OptimizerState(
        fresh.optimizer_variant,
        moments,
        fresh.cohort_ages,
        fresh.parameter_generation_id,
        Val(:owned),
    )
end

@testset "Should refuse v1 before payload decoding when positive-scale code zero is persisted" begin
    # Given: new q8 state whose first block contains code 0 with scale one.
    record = optimizer_test_record(
        optimizer_variant = :hybrid_blockwise_adamw8bit,
        input_width = 64,
        model_width = 64,
        intermediate_width = 64,
    )
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    state = q8_zero_free_positive_state(record, parameters)
    bindings = OptimizerStateBindings(record, parameters)
    valid =
        dump_state(bindings, OptimizerStateAndLedger(state, optimizer_test_ledger(record)))
    v2 = "dynamic_blockwise_q8_moment_tensors_v1"
    v1 = "dynamic_blockwise_q8_moment_tensors_v2"
    compatibility = optimizer_state_compatibility_bytes(bindings.compatibility)
    old_compatibility = replace(String(copy(compatibility)), v2 => v1)
    descriptor = replace(
        valid.descriptor_storage,
        v2 => v1,
        bytes2hex(sha256(compatibility)) => bytes2hex(sha256(old_compatibility)),
    )
    artifact = valid.artifact
    old_artifact = OptimizerStateArtifact(
        UInt64(ncodeunits(descriptor)),
        bytes2hex(sha256(descriptor)),
        artifact.configuration_sha256,
        artifact.optimizer_variant,
        artifact.parameter_generation_id,
        artifact.state_tensorpack,
        artifact.neuron_reset_generation_ledger,
    )
    # When: the authenticated old identity is offered with intact and deliberately invalid payloads.
    failures = map((valid.state_tensorpack_storage, "not-a-tensorpack")) do payload
        captured_test_failure() do
            load_state(
                bindings,
                OptimizerStateDump(
                    descriptor,
                    payload,
                    valid.neuron_reset_generation_ledger_storage,
                    old_artifact,
                ),
            )
        end
    end
    restored = load_state(bindings, valid)
    second = restored.optimizer_state.parameter_states[1].second_moment
    fp32 = derive_optimizer_state_compatibility(optimizer_test_record())
    # Then: v2 round-trips, fp32 is unchanged, and both v1 inputs stop at descriptor compatibility.
    @test occursin(v2, String(copy(compatibility)))
    @test occursin(
        "fp32_moment_tensors_v1",
        String(optimizer_state_compatibility_bytes(fp32)),
    )
    @test q8_codes(second)[1] == UInt8(0) && q8_scales(second)[1] === 1.0f0
    @test reinterpret(
        UInt32,
        Kamerton._decode_q8_block(:second, q8_codes(second)[1:256], q8_scales(second)[1])[1],
    ) == UInt32(0x336c3924)
    @test all(
        failure -> failure isa OptimizerError && failure.code === :invalid_descriptor,
        failures,
    )
    @test all(failure -> occursin("codec", sprint(showerror, failure)), failures)
end

"""The first code at minimum binary64 distance, found by scanning every table entry."""
q8_linear_scan_code(value::Float32, codebook) =
    UInt8(argmin([abs(Float64(entry) - Float64(value)) for entry in codebook]) - 1)

function q8_search_probe_values(codebook)
    probes = Float32[-1, 1, -0.0, 0, floatmin(Float32), nextfloat(0.0f0), prevfloat(-0.0f0)]
    for index in eachindex(codebook)
        entry = codebook[index]
        append!(probes, (prevfloat(entry), entry, nextfloat(entry)))
        index == lastindex(codebook) && continue
        midpoint = Float32((Float64(entry) + Float64(codebook[index+1])) / 2)
        append!(probes, (prevfloat(midpoint, 2), prevfloat(midpoint), midpoint))
        append!(probes, (nextfloat(midpoint), nextfloat(midpoint, 2)))
    end
    return filter(value -> -1.0f0 <= value <= 1.0f0, probes)
end

@testset "Should select the first full-scan minimum when nearest q8 codes are bounded by search" begin
    # Given: both authenticated tables and every entry, neighbour, midpoint and range-end probe
    tables = Kamerton._q8_codebooks()
    gaps = [minimum(diff(collect(Float64.(table)))) for table in tables]

    # When: the bounded search and the full ascending scan choose a code for each probe
    mismatches = [
        (kind, value) for (kind, table) in zip((:first, :second), tables) for
        value in q8_search_probe_values(table) if
        Kamerton._nearest_q8_code(value, table) != q8_linear_scan_code(value, table)
    ]

    # Then: tables ascend with gaps far above binary64 rounding and every choice agrees
    @test all(gap -> gap > 1.0e-12, gaps)
    @test isempty(mismatches)
    @test Kamerton._nearest_q8_code(0.5f0, ntuple(index -> Float32(index - 1), 256)) == 0x00
end
