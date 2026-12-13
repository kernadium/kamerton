@testset "Should reject unknown or misplaced configuration fields when only the closed DTO is admitted" begin
    # Given: canonical bytes and three unknown-field or missing-field mutations.
    original =
        serialize_configuration(canonical_configuration_record(include_optimizer = true))
    original_text = String(copy(original))
    mutations = (
        replace(
            original_text,
            "\"workload_configuration\":" => "\"unknown_workload_configuration\":",
        ),
        replace(
            original_text,
            "\"input_width\":8" => "\"input_width\":8,\"parameter_seed\":\"0x0000000000000000\"",
        ),
        replace(
            original_text,
            "\"variant_payload\":{}" => "\"unknown_optimizer_field\":\"unknown_value\"",
        ),
    )

    # When: each altered byte source authenticates under its own digest and reaches strict decoding.
    for mutation in mutations
        payload = Vector{UInt8}(codeunits(mutation))
        @test payload != original
        action =
            () -> validate_configuration(
                parse_configuration(
                    payload;
                    expected_byte_count = length(payload),
                    expected_sha256 = configuration_sha256(payload),
                ),
            )

        # Then: closed-schema decoding refuses missing or unexpected fields without aliasing.
        @test_throws ConfigurationError action()
    end
end

@testset "Should authenticate retained lineage when runner reset material crosses the consumer port" begin
    # Given: a real initialization record and the optimizer's existing scalar request contract.
    configuration = optimizer_test_record()
    model = configuration.model_configuration
    parameters = initialize_parameters(model, test_initialization_input(0))
    state = OptimizerStateAndLedger(
        create_state(configuration.optimizer_configuration, model, parameters),
        optimizer_test_ledger(configuration),
    )
    bindings, request = optimizer_test_reset_request(configuration, parameters, state)
    provider = Kamerton._InitializationResetMaterialProvider(
        configuration,
        optimizer_test_initialization(configuration),
    )
    before = dump_state(bindings, state)

    # When: runner authentication precedes reset sampling and a valid-but-foreign seed is retried.
    candidate = reset_state(
        model,
        configuration.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        provider,
    )
    source = request.authorities
    values = (; (name => getfield(source, name) for name in fieldnames(typeof(source)))...)
    foreign = OptimizerResetAuthorityValues(;
        merge(values, (parameter_seed_identity = "0x0000000000000001",))...,
    )
    foreign_request = OptimizerResetRequest(
        parameters,
        state,
        request.selected_coordinates,
        Vector{UInt8}(codeunits(request.generation_ledger_payload)),
        foreign,
    )
    failure = captured_test_failure(
        () -> reset_state(
            model,
            configuration.optimizer_configuration,
            bindings.configuration_sha256,
            foreign_request,
            provider,
        ),
    )

    # Then: the lineage-owned seed is enforced and failure publishes no mutation.
    @test candidate.parameter_registry.parameter_generation_id !=
          parameters.parameter_generation_id
    @test failure isa OptimizerError
    @test occursin("initialization lineage", failure.message)
    @test dump_state(bindings, state).descriptor_storage == before.descriptor_storage
    @test dump_state(bindings, state).state_tensorpack_storage ==
          before.state_tensorpack_storage
    graph_lineage = test_initialization_record(model)
    @test_throws OptimizerError Kamerton._InitializationResetMaterialProvider(
        configuration,
        graph_lineage,
    )
end

@testset "Should match exact OPT-STATE-001 maxima when all longest legal descriptor members encode" begin
    # Given: the independent OPT-STATE-001 maximizing projection and current descriptor KAT.
    source = optimizer_test_record(optimizer_variant = :hybrid_blockwise_adamw8bit)
    document = Kamerton._optimizer_state_compatibility_document(
        derive_optimizer_state_compatibility(source),
    )
    document["model_sha256"] = "f"^64
    document["beta_one"] = Float64(reinterpret(Float32, UInt32(0x35863973)))
    document["beta_two"] = document["beta_one"]

    # When: current projection and descriptor encode with independent maximum member identities.
    projection = OptimizerStateCompatibility(Kamerton._canonical_json(document))
    identity = Kamerton._OptimizerPayloadIdentity(typemax(UInt64), "f"^64)
    descriptor = Kamerton._encode_optimizer_descriptor(
        "f"^64,
        projection,
        :hybrid_blockwise_adamw8bit,
        ParameterGenerationId("f"^64),
        identity,
        identity,
    )

    # Then: exact current bounds and retained digests agree and decode without truncation.
    @test length(optimizer_state_compatibility_bytes(projection)) == 707
    @test optimizer_state_compatibility_sha256(projection) ==
          "4a92c111b88598da2c096137ad10c8c3ab8abf8583c33b1d57f69c759b35aa3a"
    @test length(descriptor) == 1404
    @test bytes2hex(Kamerton.sha256(descriptor)) ==
          "be18a6e3aa8343191a2059bc4a3b617d2bf01b25b4ae211e70372c48c926c28d"
    @test Kamerton._decode_optimizer_descriptor(descriptor).state_identity.byte_count ==
          typemax(UInt64)
    oversized = vcat(descriptor, UInt8(' '))
    @test length(oversized) == 1405
    refusal = captured_test_failure(() -> Kamerton._decode_optimizer_descriptor(oversized))
    @test refusal isa OptimizerError
    @test refusal.code == :payload_extent_out_of_bounds
end

@testset "Should separate graph workload and seed when current configuration identities are derived" begin
    # Given: the independently retained current canonical configuration and model KAT.
    record = canonical_configuration_record(include_optimizer = true)
    model = record.model_configuration
    prediction = WorkloadConfiguration(batch_size = 2, loss_identity = nothing)
    changed = configuration_identity_replace(record; workload = prediction)

    # When: full run and closed model identities are derived independently.
    model_bytes = model_identity_bytes(model)
    source_projection = derive_optimizer_state_compatibility(record)
    target_projection = derive_optimizer_state_compatibility(changed)

    # Then: model has exactly seven fields and the workload changes only full run identity.
    @test length(fieldnames(ModelConfiguration)) == 7
    @test length(model_bytes) == 228
    @test model_sha256(model) ==
          "44822d4be0f9aee7210ad2e7f862bc848ba11d4dda37a2d0eab8256a2b403c1b"
    @test serialize_configuration(record) != serialize_configuration(changed)
    @test optimizer_state_compatibility_bytes(source_projection) ==
          optimizer_state_compatibility_bytes(target_projection)
    @test !hasproperty(model, :parameter_seed)
    @test !hasproperty(model, :batch_size)
    @test !hasproperty(model, :loss_identity)
    @test_throws MethodError initialize_parameters(model)
    @test_throws ConfigurationError WorkloadConfiguration(
        batch_size = 0,
        loss_identity = nothing,
    )
end

@testset "Should require authenticated explicit seeds when production parameters initialize" begin
    # Given: separately authenticated input bytes and the same immutable model.
    model = optimizer_test_record().model_configuration
    payload = initialization_input_bytes(0)
    input = decode_initialization_input(
        payload;
        expected_byte_count = length(payload),
        expected_sha256 = initialization_input_sha256(payload),
    )
    fill!(payload, 0)

    # When: production sampling consumes that authority and another explicit seed.
    first = initialize_parameters(model, input)
    replay = initialize_parameters(model, test_initialization_input(0))
    different = initialize_parameters(model, test_initialization_input(1))

    # Then: the input owns its bytes, exact replay is stable, and another seed changes material.
    @test first.parameter_generation_id == replay.parameter_generation_id
    @test first.parameter_generation_id != different.parameter_generation_id
    @test input.canonical_storage == "{\"parameter_seed\":\"0x0000000000000000\"}"
    @test_throws ConfigurationError initialization_input_bytes(true)
    @test_throws ConfigurationError initialization_input_bytes(big(2)^64)
    @test_throws ConfigurationError decode_initialization_input(
        initialization_input_bytes(0);
        expected_byte_count = 39,
        expected_sha256 = "f"^64,
    )
    for text in (
        "{\"parameter_seed\":\"0x0000000000000000\\n\"}",
        "{\"parameter_seed\":\"0x0000000000000000\",\"parameter_seed\":\"0x0000000000000000\"}",
        "{\"parameter_seed\":0}",
    )
        bytes = Vector{UInt8}(codeunits(text))
        @test_throws ConfigurationError decode_initialization_input(
            bytes;
            expected_byte_count = length(bytes),
            expected_sha256 = initialization_input_sha256(bytes),
        )
    end
end

@testset "Should match current ordinary initialization KATs when graph and training lineage encode" begin
    # Given: canonical reference test_initialization_records.py exact independent references.
    source = canonical_configuration_record(include_optimizer = true)
    parameter_reference = InitializationArtifactReference(
        name = "initial_parameters",
        path = "objects/initial-parameters.tensorpack",
        byte_count = 257,
        sha256 = "a"^64,
    )
    state_reference = InitializationArtifactReference(
        name = "initial_optimizer_state_tensorpack",
        path = "objects/initial-state.tensorpack",
        byte_count = 1024,
        sha256 = "b"^64,
    )
    input = test_initialization_input(0x0123456789abcdef)

    # When: each current ordinary record is produced and authenticated again.
    for (training, count, expected) in (
        (false, 998, "493e0b886e204068490ad8a77ea8ec3b99a8644b9e1067a89f9a580490b87df0"),
        (true, 1271, "5ec4da453ad2c6c54939d1c0e11d5830902367d3dbedc9061f5eb3bef02dc78a"),
    )
        configuration = configuration_identity_replace(
            source;
            workload = nothing,
            optimizer = training ? source.optimizer_configuration : nothing,
        )
        record = initialization_record(
            configuration,
            input,
            parameter_reference,
            "c"^64,
            training ? state_reference : nothing,
        )
        bytes = encode_initialization_record(record)
        restored = decode_initialization_record(
            bytes;
            expected_byte_count = count,
            expected_sha256 = expected,
        )

        # Then: model, exact seed, semantic maps and independently reconstructed bytes agree.
        @test length(bytes) == count
        @test initialization_record_sha256(bytes) == expected
        @test encode_initialization_record(restored) == bytes
        @test restored.parameter_seed == 0x0123456789abcdef
        @test restored.model_sha256 == model_sha256(source.model_configuration)
        mutated =
            replace(String(copy(bytes)), "h_fanin_d1_v1" => "unknown_initialization_v1")
        @test mutated != String(copy(bytes))
        changed = Vector{UInt8}(codeunits(mutated))
        @test_throws ConfigurationError decode_initialization_record(
            changed;
            expected_byte_count = length(changed),
            expected_sha256 = initialization_record_sha256(changed),
        )
        fill!(bytes, 0)
        @test initialization_record_sha256(encode_initialization_record(restored)) ==
              expected
    end
    @test_throws ConfigurationError initialization_record(
        source,
        input,
        parameter_reference,
        "c"^64,
        state_reference,
    )
    @test_throws ConfigurationError initialization_record(
        configuration_identity_replace(source; workload = nothing),
        input,
        parameter_reference,
        "c"^64,
        nothing,
    )
end
