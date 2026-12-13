function _reactant_capture_fixture(execution::ExecutionConfiguration, loss_identity::Symbol)
    core, is_mse = Kamerton, loss_identity === :mean_squared_error
    loss_val = is_mse ? Val(:mse) : Val(:softmax_cross_entropy)
    model, params_h, _, _ = _exact_dyadic_parity_fixture(Core.BFloat16, is_mse, loss_val)
    optimizer = OptimizerConfiguration(;
        optimizer_variant = :adamw32,
        variant_payload = OptimizerVariantPayload(),
        learning_rate = 0.0001,
        beta_one = 0.9,
        beta_two = 0.999,
        optimizer_epsilon = 1.0e-8,
        weight_decay = 0.1,
    )
    cfg = ConfigurationRecord(;
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = WorkloadConfiguration(; batch_size = 2, loss_identity),
        optimizer_configuration = optimizer,
        execution_configuration = execution,
    )
    seed = is_mse ? UInt64(0x0135) : UInt64(0x0246)
    entries = Tuple(
        core.ParameterRegistryEntry(
            desc,
            String(
                copy(reinterpret(UInt8, vec(a isa AbstractMatrix ? permutedims(a) : a))),
            ),
            Val(:owned),
        ) for (desc, a) in
        zip(plan_parameter_shapes(model), core._compute_params_to_tuple(params_h))
    )
    gen_id = core._parameter_generation_id(entries)
    parameters = core.ParameterRegistry(model, entries, gen_id, Val(:owned))
    initialization = test_initialization_record(model; seed, optimizer, parameters)
    state = OptimizerStateAndLedger(
        create_state(optimizer, model, parameters),
        NeuronResetGenerationLedger(initialization.sha256),
    )
    input = canonical_tensor_view(
        Float32[0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5],
        (UInt64(2), UInt64(4)),
    )
    target =
        is_mse ?
        canonical_tensor_view(Float32[0.25, -0.5, -0.125, 0.75], (UInt64(2), UInt64(2))) :
        canonical_tensor_view(UInt32[0, 1], (UInt64(2),))
    return (; configuration = cfg, parameters, initialization, state, input, target)
end

function _reactant_capture_decode_check(cfg, bytes, expected_batch, expected_gen, groups)
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    art = RunnerArtifactPayload(
        RunnerOutputDeclaration("diagnostic_capture", pack..., "capture.tensorpack"),
        bytes,
    )
    dec = Kamerton._runner_capture_decode(cfg, art)
    @test dec.groups == groups
    @test dec.metadata["batch_identity"] == expected_batch
    @test dec.metadata["parameter_generation_id"] == expected_gen
    @test dec.metadata["numeric_mode"] == String(cfg.execution_configuration.compute_dtype)
    @test dec.metadata["capture_numeric_trace"] === false
    return dec
end

function _reactant_capture_bwd_and_cache(executor, fixture, rows, cfg_doc, groups, sub)
    cfg = fixture.configuration
    exec = cfg.execution_configuration
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    pjson = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    bwd_out = _shipping_output_decls((
        ("backward_output", pack),
        ("gradient_snapshot", pack),
        ("diagnostic_capture", pack),
    ))
    bwd_req, _ = _shipping_wire_request("backward", exec, cfg_doc, rows.bwd, bwd_out)
    bwd_p = Kamerton._runner_native_products(
        executor,
        bwd_req,
        cfg,
        (;
            parameters = fixture.parameters,
            input = fixture.input,
            target = fixture.target,
            diagnostic_capture_groups = groups,
        ),
    )
    sub_p = Kamerton._runner_native_products(
        executor,
        bwd_req,
        cfg,
        (;
            parameters = fixture.parameters,
            input = fixture.input,
            target = fixture.target,
            diagnostic_capture_groups = sub,
        ),
    )
    fwd_req, fwd_pl = _shipping_wire_request(
        "forward",
        exec,
        cfg_doc,
        rows.pair,
        _shipping_output_decls((
            ("output", pack),
            ("loss", pack),
            ("activation_cache", pack),
        )),
    )
    f_res = _shipping_exec(executor, fwd_req, fwd_pl)
    @test f_res.exit_code == 0
    f_out = _shipping_output_map(f_res)
    cbwd_req, cbwd_pl = _shipping_wire_request(
        "backward-from-cache",
        exec,
        cfg_doc,
        (
            rows.param,
            rows.target,
            ("activation_cache", pack, "cache.tp", f_out["activation_cache"].bytes),
            ("activation_cache_report", pjson, "rep.json", f_res.report_bytes),
        ),
        bwd_out,
    )
    auth = Kamerton._runner_cache_authority(
        cbwd_req,
        cfg,
        Dict(p.reference.name => p for p in cbwd_pl),
    )
    consumed = Ref(false)
    cbwd_p = Kamerton._runner_native_products(
        executor,
        cbwd_req,
        cfg,
        (;
            parameters = fixture.parameters,
            target = fixture.target,
            cache = auth,
            cache_authority_consumed = consumed,
            diagnostic_capture_groups = groups,
        ),
    )
    @test consumed[]
    return bwd_p, sub_p, cbwd_p
end

function _reactant_capture_train_step(executor, fixture, rows, cfg_doc, groups)
    cfg = fixture.configuration
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    ts_req, ts_pl = _shipping_wire_request(
        "train-step",
        cfg.execution_configuration,
        cfg_doc,
        rows.train_step,
        _shipping_output_decls((
            Kamerton._RUNNER_TRAIN_STEP_OUTPUTS...,
            ("diagnostic_capture", pack),
        )),
    )
    ts_arts = Dict(p.reference.name => p for p in ts_pl)
    admitted = Kamerton._runner_train_step_state(cfg, ts_arts)
    ts_p = Kamerton._runner_native_products(
        executor,
        ts_req,
        cfg,
        (; artifacts = ts_arts, admitted, diagnostic_capture_groups = groups),
    )
    ts_q = Kamerton._runner_native_products(
        executor,
        ts_req,
        cfg,
        (; artifacts = ts_arts, admitted),
    )
    return ts_p, ts_q
end

function _reactant_capture_rows(fixture, all_groups)
    pack = Kamerton._RUNNER_TENSORPACK_IDENTITY
    pjson = (Kamerton._RUNNER_PROTOCOL_CONTRACT_ID, "application/json")
    base_rows = _native_train_base_rows(fixture)
    in_row = (
        "input",
        pack,
        "in.tp",
        write_tensor_pack((Kamerton._engine_tensor_record("input", fixture.input),)),
    )
    tgt_row = (
        "target",
        pack,
        "tgt.tp",
        write_tensor_pack((Kamerton._engine_tensor_record("target", fixture.target),)),
    )
    sel_row = (
        "diagnostic_capture_selection",
        pjson,
        "sel.json",
        Kamerton._canonical_json(Dict("signal_groups" => collect(all_groups))),
    )
    return (;
        param = base_rows[1],
        target = tgt_row,
        pair = (base_rows[1], in_row, tgt_row),
        bwd = (base_rows[1], in_row, tgt_row, sel_row),
        train_step = vcat(base_rows, Any[in_row, tgt_row, sel_row]),
    )
end

function _assert_reactant_capture_negative_controls(extension, mse)
    cfg = mse.configuration
    ctx = extension._reactant_compute_observe_target(cfg)
    ops =
        Kamerton._compute_prepare_graph_operands(cfg, mse.parameters, mse.input, mse.target)
    params_d = Kamerton.compute_place_parameters(ctx.backend, ops.host_params)
    bad_in = copy(ops.input_host)
    bad_in[1, 1] = Core.BFloat16(NaN32)
    target_d = Kamerton.backend_array(ctx.backend, ops.target_host)
    nan_in_err = captured_test_failure(
        () -> extension._reactant_execute_forward_backward_capture(
            ctx.backend,
            params_d,
            Kamerton.backend_array(ctx.backend, bad_in),
            target_d,
            ops.loss_kind,
            ops.rms_epsilon,
        ),
    )
    @test nan_in_err isa DataTypeError && nan_in_err.code === :nonfinite_backward_output
    fwd_host = Kamerton.compute_graph_forward_with_cache(
        Kamerton.cpu_blas_backend(),
        ops.host_params,
        ops.input_host,
        ops.rms_epsilon,
    )
    bad_out = copy(fwd_host.cache.output)
    bad_out[1, 1] = Core.BFloat16(NaN32)
    bad_cache = Kamerton.ComputeActivationCache(
        fwd_host.cache.input,
        fwd_host.cache.input_projection,
        fwd_host.cache.blocks,
        fwd_host.cache.final_normalization,
        bad_out,
    )
    nan_cache_err = captured_test_failure(
        () -> extension._reactant_execute_cached_backward_capture(
            ctx.backend,
            params_d,
            Kamerton.compute_place_activation_cache(ctx.backend, bad_cache),
            target_d,
            ops.loss_kind,
        ),
    )
    @test nan_cache_err isa DataTypeError &&
          nan_cache_err.code === :nonfinite_activation_cache
    bad_grp_err = captured_test_failure(
        () -> extension._reactant_collect_compute_capture_group!(
            Dict{String,Any}(),
            "unknown_group",
            NamedTuple(),
            (; failure = Kamerton._runner_native_error),
        ),
    )
    @test bad_grp_err isa RunnerError && bad_grp_err.code === :invalid_capture_encoding
    return nothing
end
