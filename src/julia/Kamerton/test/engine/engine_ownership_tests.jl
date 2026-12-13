@testset "Should preserve the row-major FP32 bytes when a borrowed training $role changes after publication" for role in
                                                                                                                 (
    "input",
    "target",
)
    # Given: independent little-endian words for six elements in two logical rows.
    storage = Float32[1, -2, 3, -4, 5, -6]
    source = canonical_tensor_view(storage, (UInt64(2), UInt64(3)))
    expected = hex2bytes("0000803f000000c000004040000080c00000a0400000c0c0")
    # When: serialize the actual resident-engine input record, then overwrite the caller's storage.
    record = Kamerton._engine_tensor_record(role, source)
    declaration = RunnerOutputDeclaration(
        role,
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "$role.tensorpack",
    )
    artifact = RunnerArtifactPayload(declaration, write_tensor_pack((record,)))
    identity = Kamerton._engine_tensor_identity(role, source)
    fill!(storage, 0)
    decoded = only(
        read_tensor_pack(
            Kamerton._runner_bytes(artifact.bytes);
            expected_sha256 = artifact.reference.sha256,
            resource_budget = tensorpack_budget(),
        ),
    )
    # Then: the authenticated record has its original shape, order and bytes, not the new zeros.
    @test artifact.reference.name == decoded.name == role
    @test identity == artifact.reference.sha256
    @test decoded.dtype === Kamerton.FP32 && decoded.shape == (UInt64(2), UInt64(3))
    @test Kamerton._payload_bytes(decoded) == expected
end

@testset "Should publish one complete owner when the engine is initialized" begin
    # Given: one exact tiny model configuration with deterministic initialization
    model = engine_model()

    # When: the engine facade initializes its sole parameter generation
    engine = initialize(model, test_initialization_input(0))

    # Then: ownership, generation identity, inventory, and empty cache are complete
    @test engine.model_configuration === model
    @test engine.parameter_registry.model_configuration === model
    @test engine.parameter_registry.parameter_generation_id.value ==
          "556af3caad7330265f9c58e2def1b9a445e631a2491e833bf6c6425126e5f660"
    @test length(engine.parameter_registry) == 8
    @test engine.activation_cache === nothing
    @test engine.forward_state === nothing
end

@testset "Should report scalar facts when either educational profile is queried" begin
    # Given: both closed execution profiles of the Julia educational mechanism
    profiles = (FP32_DIAGNOSTIC, BFLOAT16_CONFORMANCE)

    # When: capabilities are queried without protocol or runner projection
    snapshots = query_capabilities.(profiles)

    # Then: both expose the same fixed-order mechanism facts without acceleration claims
    @test all(snapshot -> snapshot.strict_scalar_semantics_supported, snapshots)
    @test all(
        snapshot ->
            getfield.(snapshot.dtype_capabilities, :dtype) ==
            (Kamerton.BF16, Kamerton.FP32),
        snapshots,
    )
    @test all(
        snapshot -> all(capability -> capability.type_present, snapshot.dtype_capabilities),
        snapshots,
    )
    @test all(
        snapshot ->
            !snapshot.runtime_topology_exposed &&
            !snapshot.vector_instruction_route_present &&
            !snapshot.software_managed_shared_memory_route_present,
        snapshots,
    )
    @test_throws EngineError query_capabilities(:fp32)
end

function _finite_contiguous_gradient_dict(model::ModelConfiguration)
    gradients = Dict{String,TensorView}()
    for descriptor in plan_parameter_shapes(model)
        count = Int(descriptor.shape.checked_element_count)
        storage = Memory{Float32}(undef, count)
        fill!(storage, 0.25f0)
        dims = descriptor.shape.dimensions
        strides = length(dims) == 1 ? (UInt64(1),) : (dims[2], UInt64(1))
        gradients[descriptor.name.canonical_name] = TensorView(
            Kamerton._owned_memory_storage_identity(storage);
            rank = UInt8(length(dims)),
            shape_dimensions = dims,
            strides_elements = strides,
            storage_offset_elements = UInt64(0),
            storage_extent_elements = UInt64(count),
            axis_order = length(dims) == 1 ? (UInt8(0),) : (UInt8(0), UInt8(1)),
            transform = length(dims) == 1 ? NormalizedLayoutTransform((0,), (1,)) :
                        NormalizedLayoutTransform((0, 1), (1, 1)),
            element_dtype = Kamerton.FP32,
        )
    end
    return gradients
end

@testset "Should validate contiguous and strided gradient tensors without abstract dispatch when GradientRegistry is constructed" begin
    # Given: a parameter registry with contiguous owned Float32 gradients and a strided offset view
    model = engine_model()
    parameters = initialize_parameters(model, test_initialization_input(0))
    contiguous_gradients = _finite_contiguous_gradient_dict(model)
    first_name = first(parameters).descriptor.name.canonical_name
    contiguous_view = contiguous_gradients[first_name]

    # When: GradientRegistry validates contiguous views and the typed barrier runs after warmup
    registry = GradientRegistry(parameters, copy(contiguous_gradients), Val(:owned))
    Kamerton._require_finite_gradient_tensor(contiguous_view)
    contiguous_alloc = @allocated Kamerton._require_finite_gradient_tensor(contiguous_view)

    # Then: contiguous owned storage uses the zero-allocation fast path and refuses nonfinite entries
    @test length(registry) == length(parameters)
    @test Kamerton._tensor_view_is_contiguous_full_storage(contiguous_view)
    @test contiguous_alloc == 0
    bad_contiguous = _finite_contiguous_gradient_dict(model)
    bad_contiguous[first_name].storage_identity.storage[1] = NaN32
    bad_contiguous_err = try
        GradientRegistry(parameters, bad_contiguous, Val(:owned))
        nothing
    catch caught
        caught
    end
    @test bad_contiguous_err isa EngineError &&
          bad_contiguous_err.code === :nonfinite_gradient &&
          occursin("nonfinite fp32", bad_contiguous_err.message)

    # And: a strided offset subview with NaN outside its footprint passes with zero allocations, while in-view NaN fails closed
    rows, cols = Int.(contiguous_view.shape_dimensions)
    padded_cols = cols + 1
    backing = Memory{Float32}(undef, 1 + rows * padded_cols)
    fill!(backing, NaN32)
    for r = 1:rows, c = 1:cols
        backing[1+(r-1)*padded_cols+c] = 0.5f0
    end
    strided_view = TensorView(
        Kamerton._owned_memory_storage_identity(backing);
        rank = UInt8(2),
        shape_dimensions = (UInt64(rows), UInt64(cols)),
        strides_elements = (UInt64(padded_cols), UInt64(1)),
        storage_offset_elements = UInt64(1),
        storage_extent_elements = UInt64(length(backing)),
        axis_order = (UInt8(0), UInt8(1)),
        transform = NormalizedLayoutTransform((0, 1), (1, 1)),
        element_dtype = Kamerton.FP32,
    )
    @test !Kamerton._tensor_view_is_contiguous_full_storage(strided_view)
    Kamerton._require_finite_gradient_tensor(strided_view)
    @test (@allocated Kamerton._require_finite_gradient_tensor(strided_view)) == 0
    strided_gradients = _finite_contiguous_gradient_dict(model)
    strided_gradients[first_name] = strided_view
    @test length(GradientRegistry(parameters, strided_gradients, Val(:owned))) ==
          length(parameters)
    backing[2] = Inf32
    strided_err = try
        Kamerton._require_finite_gradient_tensor(strided_view)
        nothing
    catch caught
        caught
    end
    @test strided_err isa EngineError &&
          strided_err.code === :nonfinite_gradient &&
          occursin("nonfinite fp32", strided_err.message)
end

@testset "Should match serialized TensorPack digests and pin element-independent allocations when GradientRegistry and streaming SHA-256 run" begin
    # Given: a deterministic model, parameters, optimizer state, and typed FP32 gradient snapshots
    model = engine_model()
    parameters = initialize_parameters(model, test_initialization_input(1))
    optimizer = OptimizerConfiguration(
        optimizer_variant = :adamw32,
        learning_rate = 0.01,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1e-8,
        weight_decay = 0.1,
        variant_payload = OptimizerVariantPayload(),
    )
    state = create_state(optimizer, model, parameters)
    snapshot = Vector{Float32}[
        Float32.(1:Int(entry.descriptor.shape.checked_element_count)) .* 0.125f0 for
        entry in parameters
    ]
    explicit_grad_records = Tuple(
        TensorRecord(
            name = entry.descriptor.name.canonical_name,
            dtype = Kamerton.FP32,
            shape = entry.descriptor.shape.dimensions,
            payload = codeunits(Kamerton._float32_storage(snapshot[index])),
        ) for (index, entry) in enumerate(parameters)
    )

    # When: streaming digest helpers hash gradients and optimizer state
    streamed_grad_sha = Kamerton._optimizer_gradient_sha256(parameters, snapshot)
    streamed_state_sha = Kamerton._optimizer_state_sha256(model, state)
    le_probe = Float32[1.0f0, -0.0f0, nextfloat(0.0f0)]

    # Then: little-endian IEEE bytes and streamed SHA-256 digests are bit-identical and refuse nonfinite gradients
    @test ENDIAN_BOM == 0x04030201
    @test collect(Kamerton._float32_little_endian_bytes(le_probe)) ==
          UInt8[0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00, 0x00]
    @test streamed_grad_sha == hash_tensor_pack(write_tensor_pack(explicit_grad_records))
    @test streamed_state_sha == hash_tensor_pack(
        write_tensor_pack(Kamerton._optimizer_state_records(state, model)),
    )
    bad_snapshot = deepcopy(snapshot)
    bad_snapshot[1][1] = NaN32
    bad_snapshot_err = try
        Kamerton._optimizer_gradient_sha256(parameters, bad_snapshot)
        nothing
    catch caught
        caught
    end
    @test bad_snapshot_err isa OptimizerError &&
          bad_snapshot_err.code === :nonfinite_state &&
          occursin("optimizer value is nonfinite", bad_snapshot_err.message)

    # And: GradientRegistry validation and _optimizer_gradient_sha256 allocations stay bounded independently of element count
    large_model = ModelConfiguration(
        input_width = UInt64(64),
        model_width = UInt64(128),
        intermediate_width = UInt64(256),
        block_count = UInt64(2),
        output_width = UInt64(64),
        output_bias = true,
        rms_epsilon = 1.0e-5,
    )
    large_parameters = initialize_parameters(large_model, test_initialization_input(2))
    large_elements =
        sum(Int(entry.descriptor.shape.checked_element_count) for entry in large_parameters)
    large_payload_bytes = 4 * large_elements
    @test large_payload_bytes > 500_000
    large_gradients = _finite_contiguous_gradient_dict(large_model)
    large_snapshot = Vector{Float32}[
        fill(0.25f0, Int(entry.descriptor.shape.checked_element_count)) for
        entry in large_parameters
    ]
    # Warmup once before pinning allocations
    GradientRegistry(large_parameters, copy(large_gradients), Val(:owned))
    Kamerton._optimizer_gradient_sha256(large_parameters, large_snapshot)
    reg_input = copy(large_gradients)
    registry_alloc = @allocated GradientRegistry(large_parameters, reg_input, Val(:owned))
    hash_alloc =
        @allocated Kamerton._optimizer_gradient_sha256(large_parameters, large_snapshot)
    # Any per-element dispatch or full-payload copy allocates >= large_payload_bytes (> 800 KB);
    # the barrier and streaming path stay under 64 KB regardless of element count.
    @test registry_alloc < 65_536
    @test hash_alloc < 65_536
end
