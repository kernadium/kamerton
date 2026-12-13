# Shared backend-neutral unit tests for ComputeActivationCache TensorPack codecs,
# placement/round-trip invariants, and tamper/generation-mismatch refusals.

function _assert_cache_refusal(fn, err_type, code::Symbol, needle::String)
    err = captured_test_failure(fn)
    @test err isa err_type && err.code === code
    @test occursin(needle, err.message)
    return nothing
end

function _patch_cache_record(records, name::String, mutate)
    return Tuple(
        r.name == name ?
        TensorRecord(;
            name = r.name,
            dtype = r.dtype,
            shape = r.shape,
            payload = mutate(copy(Kamerton._payload_bytes(r))),
        ) : r for r in records
    )
end

function _host_cache_test_configuration(
    model::Kamerton.ModelConfiguration,
    batch_size::Int,
    storage_dtype::Symbol,
    loss_identity::Symbol,
)
    return Kamerton.ConfigurationRecord(;
        contract_id = Kamerton.CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = Kamerton.WorkloadConfiguration(;
            batch_size = UInt64(batch_size),
            loss_identity,
        ),
        execution_configuration = Kamerton.ExecutionConfiguration(;
            engine_id = "julia",
            backend_id = "cpu_blas",
            provider_id = "julia_project_owned_blas",
            configuration_id = "cache_contract",
            target_id = "native",
            device_id = "cpu",
            master_dtype = :fp32,
            compute_dtype = storage_dtype,
            accumulation_dtype = :fp32,
            storage_dtype,
            materialization_permission = "none",
        ),
        optimizer_configuration = nothing,
    )
end

@testset "Should match GRAPH-001 activation-cache plans and round-trip TensorPacks when compute_graph_forward_with_cache runs [dtype=$dtype, blocks=$block_count, aliases=$include_aliases]" for dtype in
                                                                                                                                                                                                 (
        :bf16,
        :fp32,
    ),
    block_count in (1, 2),
    include_aliases in (false, true)

    # Given: a deterministic model configuration, parameters, and finite inputs/targets
    backend = Kamerton.cpu_blas_backend()
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(3),
        model_width = UInt64(4),
        intermediate_width = UInt64(5),
        output_width = UInt64(2),
        block_count = UInt64(block_count),
        output_bias = true,
        rms_epsilon = 1.0f-5,
    )
    cfg = _host_cache_test_configuration(model, 2, dtype, :mean_squared_error)
    registry = Kamerton.initialize_parameters(model, test_initialization_input(13))
    params = Kamerton.compute_parameters_from_registry(model, registry)
    T = dtype === :bf16 ? Core.BFloat16 : Float32
    input_t = Kamerton.compute_cast(T, Float32[0.5 -0.25 0.75; -0.5 0.25 -0.125])
    target_t = Kamerton.compute_cast(T, Float32[0.25 -0.5; -0.125 0.75])
    rms_eps = Float32(model.rms_epsilon)

    # When: forward_with_cache executes and serializes/restores through TensorPack
    plain = Kamerton.compute_graph_forward(backend, params, input_t, rms_eps)
    fwd = Kamerton.compute_graph_forward_with_cache(
        backend,
        params,
        input_t,
        target_t,
        Val(:mse),
        rms_eps,
    )
    records = Kamerton.compute_activation_cache_records(
        fwd.cache;
        params = include_aliases ? params : nothing,
        include_aliases,
    )
    digest = Kamerton.compute_activation_cache_digest(records)
    bytes = write_tensor_pack(records)
    decoded = read_tensor_pack(
        bytes;
        expected_sha256 = digest,
        resource_budget = TensorPackResourceBudget(;
            maximum_file_byte_count = length(bytes),
            maximum_tensor_count = max(1, length(records)),
            maximum_total_payload_byte_count = length(bytes),
        ),
    )
    restored = Kamerton.compute_restore_activation_cache(
        cfg,
        decoded;
        expected_digest = digest,
        params = include_aliases ? params : nothing,
        include_aliases,
    )
    placed = Kamerton.compute_place_activation_cache(backend, restored)
    roundtrip_host = Kamerton.compute_activation_cache_to_host(backend, placed)
    auth = Kamerton.compute_authenticate_activation_cache(
        restored,
        model,
        registry.parameter_generation_id,
        "batch_01";
        params = include_aliases ? params : nothing,
        include_aliases,
    )
    validated = Kamerton.compute_validate_activation_cache(
        auth,
        model,
        registry.parameter_generation_id,
        "batch_01",
        dtype;
        params = include_aliases ? params : nothing,
        include_aliases,
    )

    # Then: outputs, loss, exact GRAPH-001 plan inventory, aliases, and restored tensors match bit-for-bit
    expected_plan =
        include_aliases ? Kamerton._runner_graph_cache_plan(cfg) :
        Kamerton._runner_device_cache_plan(cfg)
    @test Kamerton.compute_activation_cache_plan(cfg; include_aliases) == expected_plan
    @test fwd.output == plain.output
    @test fwd.final_normalization == plain.final_normalization
    @test fwd.loss === Kamerton.compute_mse_loss(plain.output, target_t)
    @test Tuple((r.name, r.dtype, r.shape) for r in records) == expected_plan
    @test restored.input == fwd.cache.input
    @test restored.input_projection == fwd.cache.input_projection
    @test restored.output == fwd.cache.output
    @test restored.final_normalization.inverse_root_mean_square ==
          fwd.cache.final_normalization.inverse_root_mean_square
    @test roundtrip_host.output == fwd.cache.output
    @test validated === restored
    @test restored.blocks[1].residual_stream === restored.input_projection
    if block_count == 2
        @test restored.blocks[2].residual_stream === restored.blocks[1].next_residual_stream
    end
    @test restored.final_normalization.residual_stream ===
          restored.blocks[end].next_residual_stream
end

@testset "Should refuse tampered, corrupt, nonfinite, and generation-mismatched activation caches when validation runs" begin
    # Given: a valid BF16 2-block activation cache and authenticated envelope
    backend = Kamerton.cpu_blas_backend()
    model = Kamerton.ModelConfiguration(;
        input_width = UInt64(3),
        model_width = UInt64(4),
        intermediate_width = UInt64(5),
        output_width = UInt64(2),
        block_count = UInt64(2),
        output_bias = false,
        rms_epsilon = 1.0f-5,
    )
    cfg = _host_cache_test_configuration(model, 2, :bf16, :mean_squared_error)
    reg1 = Kamerton.initialize_parameters(model, test_initialization_input(17))
    reg2 = Kamerton.initialize_parameters(model, test_initialization_input(19))
    params = Kamerton.compute_parameters_from_registry(model, reg1)
    input_t =
        Kamerton.compute_cast(Core.BFloat16, Float32[0.5 -0.25 0.75; -0.5 0.25 -0.125])
    fwd = Kamerton.compute_graph_forward_with_cache(
        backend,
        params,
        input_t,
        Float32(model.rms_epsilon),
    )
    records = Kamerton.compute_activation_cache_records(fwd.cache)
    digest = Kamerton.compute_activation_cache_digest(records)
    auth = Kamerton.compute_authenticate_activation_cache(
        fwd.cache,
        model,
        reg1.parameter_generation_id,
        "batch_auth",
    )

    # When: corrupt, tampered, nonfinite, unaliased, and mismatched caches are evaluated
    g1, g2 = reg1.parameter_generation_id, reg2.parameter_generation_id
    c_rec = Kamerton.compute_activation_cache_records
    c_res = Kamerton.compute_restore_activation_cache
    c_auth = Kamerton.compute_authenticate_activation_cache
    c_val = Kamerton.compute_validate_activation_cache
    c_dig = Kamerton.compute_activation_cache_digest
    short_params = Kamerton.ComputeModelParameters(
        params.input_weight,
        (params.blocks[1],),
        params.final_scale,
        params.output_weight,
        params.output_bias,
    )
    extra_rec = TensorRecord(;
        name = "unexpected",
        dtype = Kamerton.FP32,
        shape = (UInt64(1),),
        payload = zeros(UInt8, 4),
    )
    bad_dtype_recs = (
        TensorRecord(;
            name = "input",
            dtype = Kamerton.FP32,
            shape = records[1].shape,
            payload = zeros(UInt8, 4 * Int(prod(records[1].shape))),
        ),
        records[2:end]...,
    )
    bad_shape_recs = (
        TensorRecord(;
            name = "input",
            dtype = records[1].dtype,
            shape = (UInt64(prod(records[1].shape)),),
            payload = Kamerton._payload_bytes(records[1]),
        ),
        records[2:end]...,
    )
    other_model = Kamerton.ModelConfiguration(;
        input_width = UInt64(3),
        model_width = UInt64(4),
        intermediate_width = UInt64(5),
        output_width = UInt64(2),
        block_count = UInt64(1),
        output_bias = false,
        rms_epsilon = 1.0f-5,
    )

    # Then: every planted tamper, schema error, nonfinite value, alias mismatch, and identity mismatch fails closed
    _assert_cache_refusal(
        () -> c_rec(fwd.cache; include_aliases = true),
        EngineError,
        :invalid_cache_encoding,
        "matching model parameters",
    )
    _assert_cache_refusal(
        () -> c_rec(fwd.cache; params = short_params, include_aliases = true),
        EngineError,
        :stale_or_missing_cache,
        "block count",
    )
    tampered_recs = _patch_cache_record(records, "output", b -> (b[1] ⊻= 0x01; b))
    _assert_cache_refusal(
        () -> c_res(cfg, tampered_recs; expected_digest = digest),
        EngineError,
        :stale_or_missing_cache,
        "integrity digest",
    )
    for bad_inv in (records[2:end], (records..., extra_rec), (records..., records[1]))
        _assert_cache_refusal(
            () -> c_res(cfg, bad_inv),
            RunnerError,
            :invalid_cache_encoding,
            "inventory",
        )
    end
    for bad_meta in (bad_dtype_recs, bad_shape_recs)
        _assert_cache_refusal(
            () -> c_res(cfg, bad_meta),
            RunnerError,
            :invalid_cache_encoding,
            "dtype or shape",
        )
    end
    nan_recs = _patch_cache_record(records, "output", b -> (b[1:2] = UInt8[0xc0, 0x7f]; b))
    _assert_cache_refusal(
        () -> c_res(cfg, nan_recs),
        DataTypeError,
        :nonfinite_activation_cache,
        "nonfinite value in output",
    )
    for (m, g, b_id, dt, needle) in (
        (model, g2, "batch_auth", :bf16, "parameter generation"),
        (other_model, g1, "batch_auth", :bf16, "model configuration"),
        (model, g1, "other_batch", :bf16, "batch identity"),
        (model, g1, "batch_auth", :fp32, "storage dtype"),
    )
        _assert_cache_refusal(
            () -> c_val(auth, m, g, b_id, dt),
            EngineError,
            :stale_or_missing_cache,
            needle,
        )
    end
    mut_c = deepcopy(fwd.cache)
    mut_a = c_auth(mut_c, model, g1, "batch_auth")
    mut_c.blocks[1].gated_activation[1, 1] =
        Kamerton.compute_cast_scalar(Core.BFloat16, 42.0f0)
    _assert_cache_refusal(
        () -> c_val(mut_a, model, g1, "batch_auth", :bf16),
        EngineError,
        :stale_or_missing_cache,
        "integrity digest",
    )
    nan_c = deepcopy(fwd.cache)
    nan_c.output[1, 1] = Kamerton.compute_cast_scalar(Core.BFloat16, NaN32)
    _assert_cache_refusal(
        () -> c_auth(nan_c, model, g1, "batch_auth"),
        DataTypeError,
        :nonfinite_activation_cache,
        "nonfinite value",
    )
    lnan_c = deepcopy(fwd.cache)
    lnan_a = c_auth(lnan_c, model, g1, "batch_auth")
    lnan_c.blocks[1].mean_square[1] = NaN32
    _assert_cache_refusal(
        () -> c_val(lnan_a, model, g1, "batch_auth", :bf16),
        DataTypeError,
        :nonfinite_activation_cache,
        "nonfinite value",
    )
    alias_a = c_auth(fwd.cache, model, g1, "batch_auth"; params, include_aliases = true)
    _assert_cache_refusal(
        () -> c_val(alias_a, model, g1, "batch_auth", :bf16; include_aliases = false),
        EngineError,
        :stale_or_missing_cache,
        "alias mode",
    )
    fp16_cfg = _host_cache_test_configuration(model, 2, :fp16, :mean_squared_error)
    for fn in (
        () -> Kamerton.compute_activation_cache_plan(fp16_cfg),
        () -> c_res(fp16_cfg, records),
    )
        _assert_cache_refusal(
            fn,
            DataTypeError,
            :unsupported_storage_dtype,
            "storage dtype",
        )
    end

    # Full-mode alias consistency, scale authentication, and compact alias-identity checks
    full_recs = c_rec(fwd.cache; params, include_aliases = true)
    full_dig = c_dig(full_recs)
    for mutate_restored in (
        c -> (
            c.blocks[1].residual_stream[1, 1] =
                Kamerton.compute_cast_scalar(Core.BFloat16, 7.5f0)
        ),
        c -> (
            c.final_normalization.residual_stream[1, 1] =
                Kamerton.compute_cast_scalar(Core.BFloat16, 7.5f0)
        ),
    )
        restored_full = c_res(
            cfg,
            full_recs;
            expected_digest = full_dig,
            params,
            include_aliases = true,
        )
        compact_a = c_auth(restored_full, model, g1, "batch_full_compact")
        mutate_restored(restored_full)
        _assert_cache_refusal(
            () -> c_val(compact_a, model, g1, "batch_full_compact", :bf16),
            EngineError,
            :stale_or_missing_cache,
            "integrity digest",
        )
    end
    b1, fn = fwd.cache.blocks[1], fwd.cache.final_normalization
    unaliased_b1 = Kamerton.ComputeBlockActivationCache(
        copy(b1.residual_stream),
        b1.mean_square,
        b1.inverse_root_mean_square,
        b1.normalized,
        b1.up_projection,
        b1.gate_projection,
        b1.gated_activation,
        b1.next_residual_stream,
    )
    unaliased_fn = Kamerton.ComputeFinalNormCache(
        copy(fn.residual_stream),
        fn.mean_square,
        fn.inverse_root_mean_square,
        fn.normalized,
    )
    for unaliased_c in (
        Kamerton.ComputeActivationCache(
            fwd.cache.input,
            fwd.cache.input_projection,
            (unaliased_b1, fwd.cache.blocks[2]),
            fn,
            fwd.cache.output,
        ),
        Kamerton.ComputeActivationCache(
            fwd.cache.input,
            fwd.cache.input_projection,
            fwd.cache.blocks,
            unaliased_fn,
            fwd.cache.output,
        ),
    )
        _assert_cache_refusal(
            () -> c_auth(unaliased_c, model, g1, "batch_unaliased"),
            EngineError,
            :stale_or_missing_cache,
            "alias their canonical source",
        )
    end
    _assert_cache_refusal(
        () -> c_res(cfg, full_recs; expected_digest = full_dig, include_aliases = true),
        EngineError,
        :invalid_cache_encoding,
        "matching model parameters",
    )
    assert_full_patch(name, patch, err_t, code, needle) =
        let
            patched = _patch_cache_record(full_recs, name, patch)
            _assert_cache_refusal(
                () -> c_res(
                    cfg,
                    patched;
                    expected_digest = c_dig(patched),
                    params,
                    include_aliases = true,
                ),
                err_t,
                code,
                needle,
            )
        end
    for rec_name in (
        "blocks.00000000.residual_stream",
        "blocks.00000001.residual_stream",
        "final_normalization.residual_stream",
    )
        assert_full_patch(
            rec_name,
            b -> (b[2] ⊻= 0x01; b),
            EngineError,
            :stale_or_missing_cache,
            "residual_stream alias disagrees",
        )
    end
    for rec_name in
        ("blocks.00000000.normalization_scale", "final_normalization.normalization_scale")
        assert_full_patch(
            rec_name,
            b -> (b[1:2] = UInt8[0x00, 0x41]; b),
            EngineError,
            :stale_or_missing_cache,
            "normalization_scale alias disagrees",
        )
        assert_full_patch(
            rec_name,
            b -> (b[1:2] = UInt8[0xc0, 0x7f]; b),
            DataTypeError,
            :nonfinite_activation_cache,
            "nonfinite value in " * rec_name,
        )
    end
end
