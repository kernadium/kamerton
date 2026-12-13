@testset "Should retain authenticated immutable q8 tables when callers inspect codebooks" begin
    # Given: the once-authenticated exact signed and unsigned OPT-STATE tables
    signed, unsigned = Kamerton._q8_codebooks()
    altered = collect(signed)
    altered[1] = 0.0f0

    # When: callers attempt mutation, corrupt authentication, midpoint, and signed-zero routes
    mutation_error = captured_test_failure(() -> setindex!(signed, 0.0f0, 1))
    authentication_error =
        captured_test_failure(() -> Kamerton._authenticate_q8_codebooks(altered, unsigned))
    linear_codebook = ntuple(index -> Float32(index - 1), 256)
    midpoint_code = Kamerton._nearest_q8_code(0.5f0, linear_codebook)
    signed_codes, _ = Kamerton._encode_q8_block(:first, Float32[-0.0, 1.0])
    nonfinite_error =
        captured_test_failure(() -> Kamerton._encode_q8_block(:first, Float32[NaN]))

    # Then: no alias can alter cached truth and all boundary laws remain exact
    @test signed isa Tuple{Vararg{Float32}}
    @test mutation_error isa MethodError
    @test signed[1] != altered[1]
    @test authentication_error isa OptimizerError
    @test authentication_error.code === :q8_codebook_authentication_failed
    @test !signbit(signed[128]) && signed[128] == 0.0f0
    @test signed[129] > 0.0f0
    @test midpoint_code == UInt8(0)
    @test signed_codes[1] == UInt8(127)
    @test nonfinite_error isa OptimizerError
    @test nonfinite_error.code === :nonfinite_state
end

@testset "Should refuse oversized persistence members before copying their bytes when given a valid artifact shape and an external member one byte beyond the closed bound" begin
    # Given: a valid artifact shape and an external member one byte beyond the closed bound
    record = optimizer_test_record()
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    state =
        create_state(record.optimizer_configuration, record.model_configuration, parameters)
    bindings = OptimizerStateBindings(record, parameters)
    valid =
        dump_state(bindings, OptimizerStateAndLedger(state, optimizer_test_ledger(record)))
    oversized = repeat("x", Int(Kamerton._OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT) + 1)

    # When: the immutable dump boundary checks extent without materializing a byte copy
    error = captured_test_failure(
        () -> OptimizerStateDump(
            valid.descriptor_storage,
            oversized,
            valid.neuron_reset_generation_ledger_storage,
            valid.artifact,
        ),
    )

    # Then: the resource refusal is typed before load can parse or hash the member
    @test error isa OptimizerError
    @test error.code === :payload_extent_out_of_bounds
end

@testset "Should refuse an oversized reset ledger before canonical JSON allocation when given a sparse but valid coordinate ledger whose exact JSON extent exceeds 16 MiB" begin
    # Given: a sparse but valid coordinate ledger whose exact JSON extent exceeds 16 MiB
    model = ModelConfiguration(
        input_width = 1,
        model_width = 1,
        intermediate_width = 215_000,
        block_count = 1,
        output_width = 1,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )
    entries =
        Tuple(NeuronResetGenerationEntry(0, intermediate, 1) for intermediate = 0:214_999)
    ledger = NeuronResetGenerationLedger("01"^32, entries)
    measured_count = Kamerton._neuron_reset_ledger_encoded_byte_count(ledger)

    # When: encoding preflights the exact scalar extent before constructing entry documents
    error = captured_test_failure(() -> Kamerton._encode_neuron_reset_ledger(model, ledger))

    # Then: arithmetic remains wide and the compatibility member bound fires atomically
    @test measured_count > Kamerton._OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT
    @test error isa OptimizerError
    @test error.code === :payload_extent_out_of_bounds
end

@testset "Should return immutable coherent payloads when a reset candidate is constructed" begin
    # Given: one authenticated reset transaction producing both retained payloads
    record = optimizer_test_record()
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    current = OptimizerStateAndLedger(
        create_state(
            record.optimizer_configuration,
            record.model_configuration,
            parameters,
        ),
        optimizer_test_ledger(record),
    )
    bindings, request = optimizer_test_reset_request(record, parameters, current)
    candidate = reset_state(
        record.model_configuration,
        record.optimizer_configuration,
        bindings.configuration_sha256,
        request,
        OptimizerTestResetProvider(record.model_configuration, false),
    )
    altered = Vector{UInt8}(codeunits(candidate.event_payload))
    altered[end] = xor(altered[end], UInt8(1))

    # When: a caller mutates its own copy and attempts to remint the candidate with it
    remint_error = captured_test_failure(
        () -> OptimizerResetCandidate(
            record.model_configuration,
            candidate.parameter_registry,
            candidate.state_and_ledger,
            Vector{UInt8}(codeunits(candidate.generation_ledger_payload)),
            candidate.generation_ledger_sha256,
            candidate.event,
            altered,
            candidate.event_sha256,
            Val(:owned),
        ),
    )

    # Then: returned bytes remain immutable and value/payload/digest coherence is enforced
    @test candidate.generation_ledger_payload isa String
    @test candidate.event_payload isa String
    @test bytes2hex(sha256(codeunits(candidate.event_payload))) == candidate.event_sha256
    @test remint_error isa OptimizerError
    @test remint_error.code === :payload_authentication_failed
end

@testset "Should roundtrip state TensorPack and admit runner extent when model exceeds sixteen MiB" begin
    # Given: Network-1 hybrid q8 configuration whose canonical state TensorPack exceeds 16 MiB
    model = ModelConfiguration(
        input_width = 32,
        model_width = 512,
        intermediate_width = 1376,
        block_count = 4,
        output_width = 1,
        output_bias = false,
        rms_epsilon = 1.0e-6,
    )
    optimizer = OptimizerConfiguration(
        variant_payload = OptimizerVariantPayload(),
        optimizer_variant = :hybrid_blockwise_adamw8bit,
        learning_rate = 0.01,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.1,
    )
    execution = ExecutionConfiguration(
        engine_id = "julia",
        backend_id = "cpu_blas",
        provider_id = "julia_project_owned_blas",
        configuration_id = "optimizer_shape_budget_test",
        target_id = "native",
        device_id = "cpu",
        master_dtype = :fp32,
        compute_dtype = :bf16,
        accumulation_dtype = :fp32,
        storage_dtype = :fp32,
        materialization_permission = "none",
    )
    record = ConfigurationRecord(
        workload_configuration = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = :mean_squared_error,
        ),
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        optimizer_configuration = optimizer,
        execution_configuration = execution,
    )
    inspect_record = ConfigurationRecord(
        workload_configuration = nothing,
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        optimizer_configuration = nothing,
        execution_configuration = execution,
    )
    parameters = Kamerton._parameter_registry_from_values(
        model,
        [
            fill(0.1f0, Int(descriptor.shape.checked_element_count)) for
            descriptor in plan_parameter_shapes(model)
        ],
        ParameterGenerationId("01"^32),
    )
    state = create_state(optimizer, model, parameters)
    bindings = OptimizerStateBindings(record, parameters)
    q8_budget = Kamerton._optimizer_state_budget(model, :hybrid_blockwise_adamw8bit)
    fp32_budget = Kamerton._optimizer_state_budget(model, :adamw32)

    # When: the above-16-MiB state is dumped, reloaded, and admitted at the runner input gate
    dumped =
        dump_state(bindings, OptimizerStateAndLedger(state, optimizer_test_ledger(record)))
    loaded = load_state(bindings, dumped)
    train_bound =
        Kamerton._runner_optimizer_source_bound(record, "optimizer_state_tensorpack")
    inspect_bound = Kamerton._runner_optimizer_source_bound(
        inspect_record,
        "optimizer_state_tensorpack",
    )

    # Then: exact model-shape budgets govern both persistence and runner source bounds
    @test q8_budget.maximum_file_byte_count > Kamerton._OPTIMIZER_MAXIMUM_MEMBER_BYTE_COUNT
    @test UInt64(ncodeunits(dumped.state_tensorpack_storage)) ==
          q8_budget.maximum_file_byte_count
    @test length(loaded.optimizer_state.parameter_states) == 19
    @test loaded.optimizer_state.cohort_ages.update_count == 0
    @test train_bound == q8_budget.maximum_file_byte_count
    @test inspect_bound == fp32_budget.maximum_file_byte_count
    @test inspect_bound > train_bound
end

@testset "Should refuse out-of-bounds state TensorPack when it exceeds shape budget" begin
    # Given: a small-model dump re-encoded with one trailing byte past the shape budget
    record = optimizer_test_record()
    parameters =
        initialize_parameters(record.model_configuration, test_initialization_input(0))
    state =
        create_state(record.optimizer_configuration, record.model_configuration, parameters)
    bindings = OptimizerStateBindings(record, parameters)
    valid =
        dump_state(bindings, OptimizerStateAndLedger(state, optimizer_test_ledger(record)))
    oversized_bytes = vcat(Vector{UInt8}(codeunits(valid.state_tensorpack_storage)), 0x00)
    oversized_identity = Kamerton._payload_identity(oversized_bytes)
    descriptor_bytes = Kamerton._encode_optimizer_descriptor(
        bindings.configuration_sha256,
        bindings.compatibility,
        bindings.optimizer_configuration.optimizer_variant,
        parameters.parameter_generation_id,
        oversized_identity,
        valid.artifact.neuron_reset_generation_ledger,
    )
    forged_artifact = OptimizerStateArtifact(
        UInt64(length(descriptor_bytes)),
        bytes2hex(sha256(descriptor_bytes)),
        bindings.configuration_sha256,
        bindings.optimizer_configuration.optimizer_variant,
        parameters.parameter_generation_id,
        oversized_identity,
        valid.artifact.neuron_reset_generation_ledger,
    )
    forged = OptimizerStateDump(
        String(descriptor_bytes),
        String(oversized_bytes),
        valid.neuron_reset_generation_ledger_storage,
        forged_artifact,
    )

    # When: load evaluates the persisted extent against the model-shape TensorPack budget
    refusal = captured_test_failure(() -> load_state(bindings, forged))

    # Then: load refuses with payload_extent_out_of_bounds before parsing TensorPack records
    @test refusal isa OptimizerError
    @test refusal.code === :payload_extent_out_of_bounds
end

@testset "Should keep both q8 codebooks strictly ascending when tables are loaded" begin
    # Given: the authenticated signed and unsigned 8-bit moment codebooks
    signed_table, unsigned_table = Kamerton._q8_codebooks()

    # When: consecutive entries in both tables are compared in ascending code order
    signed_ascending = all(signed_table[index] < signed_table[index+1] for index = 1:255)
    unsigned_ascending =
        all(unsigned_table[index] < unsigned_table[index+1] for index = 1:255)

    # Then: each table holds 256 finite strictly ascending binary32 values
    @test length(signed_table) == 256
    @test length(unsigned_table) == 256
    @test all(isfinite, signed_table)
    @test all(isfinite, unsigned_table)
    @test signed_ascending
    @test unsigned_ascending
end

@testset "Should encode long text lengths exactly when generation hashing executes" begin
    # Given: one 256-byte field with an independently calculated SHA-256 answer
    digest = SHA.SHA2_256_CTX()

    # When: the production length-prefixed text encoder hashes the field
    Kamerton._optimizer_device_update_digest_text!(digest, "x"^256)
    observed = bytes2hex(SHA.digest!(digest))

    # Then: the high length byte is retained rather than rejected or truncated
    @test observed == "a44a56a4186b82a62da767a3921002e9fe6992d1e4e626e6c80c94f39811f5ca"
end
