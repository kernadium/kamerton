# Layout-only Reactant pass-pipeline checks for preserved unmodified arguments and BF16 parity.

function _inspect_reactant_mlir(backend, step_fn, args, compile_options)
    client = Reactant.XLA.client(backend.backend_name)
    return Kamerton.backend_execution_scope(backend) do
        Reactant.MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
            mod, result =
                Reactant.Compiler.compile_mlir(ctx, step_fn, args; client, compile_options)
            ir = string(mod)
            return (;
                linear_args = length(result.linear_args),
                linear_results = length(result.linear_results),
                preserved_args = length(result.preserved_args),
                donated_count = count(result.donated_args_mask),
                barrier_count = length(collect(eachmatch(r"optimization_barrier", ir))),
                bf16_convert_count = length(
                    collect(eachmatch(r"stablehlo\.convert[^\n]*bf16", ir)),
                ),
                aliasing_output_count = length(
                    collect(eachmatch(r"tf\.aliasing_output", ir)),
                ),
            )
        end
    end
end

function _unfolded_compute_compile_options(options::Reactant.CompileOptions)
    marker = ",enzyme-hlo-generate-td{"
    pipeline = options.optimization_passes::String
    position = findfirst(marker, pipeline)
    position === nothing && error("missing layout-fold transform marker in pass pipeline")
    return Reactant.CompileOptions(;
        optimization_passes = pipeline[1:(first(position)-1)],
        xla_debug_options = options.xla_debug_options,
        sync = options.sync,
        donated_args = options.donated_args,
    )
end

function _compile_and_run_reactant(backend, step_fn, args, compile_options)
    client = Reactant.XLA.client(backend.backend_name)
    return Kamerton.backend_execution_scope(backend) do
        thunk = Reactant.Compiler.compile(step_fn, args; client, compile_options)
        return thunk(args...)
    end
end

@testset "Should preserve unmodified weights and match BF16 output bits when Reactant compiles prediction" begin
    # Given: a 16-block BF16 prediction model with 67 weights, a batch-1 input, and both pass pipelines.
    backend = REACTANT_EXTENSION.ReactantComputeBackend("cpu")
    model = ModelConfiguration(;
        input_width = UInt64(4),
        model_width = UInt64(4),
        intermediate_width = UInt64(6),
        output_width = UInt64(3),
        block_count = UInt64(16),
        output_bias = false,
        rms_epsilon = 1.0f-5,
    )
    cfg = ConfigurationRecord(;
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = WorkloadConfiguration(;
            batch_size = UInt64(1),
            loss_identity = nothing,
        ),
        optimizer_configuration = nothing,
        execution_configuration = declared_reactant_test_execution(
            "reactant_project_owned_cpu_optimizer",
        ),
    )
    registry = initialize_parameters(model, test_initialization_input(41))
    predictor = Kamerton.compute_load_prediction(backend, cfg, registry)
    input_host = Kamerton.compute_cast(Core.BFloat16, Float32[0.5 -0.25 0.75 -0.5])
    input_dev = Kamerton.backend_array(backend, input_host)
    folded_opts =
        REACTANT_EXTENSION._reactant_compute_compile_options(; donate = false, sync = true)
    unfolded_opts = _unfolded_compute_compile_options(folded_opts)
    args = (backend, predictor.params, input_dev, predictor.rms_epsilon)

    # When: prediction compiles with and without layout folding and runs twice on the loaded model.
    folded = _inspect_reactant_mlir(
        backend,
        Kamerton._compute_prediction_kernel,
        args,
        folded_opts,
    )
    unfolded = _inspect_reactant_mlir(
        backend,
        Kamerton._compute_prediction_kernel,
        args,
        unfolded_opts,
    )
    initial_buffers =
        map(Reactant.get_buffer, Kamerton._compute_params_to_tuple(predictor.params))
    first_pred = Kamerton.compute_predict!(predictor, input_host)
    second_pred = Kamerton.compute_predict!(predictor, input_host)
    final_buffers =
        map(Reactant.get_buffer, Kamerton._compute_params_to_tuple(predictor.params))
    folded_out, folded_fin, folded_sub = _compile_and_run_reactant(
        backend,
        Kamerton._compute_prediction_kernel,
        args,
        folded_opts,
    )
    unfolded_out, unfolded_fin, unfolded_sub = _compile_and_run_reactant(
        backend,
        Kamerton._compute_prediction_kernel,
        args,
        unfolded_opts,
    )

    # Then: all 68 unmodified arguments stay preserved, only 3 outputs emit, and BF16 bits match.
    @test folded.linear_args == 68
    @test folded.preserved_args == 68
    @test folded.linear_results == 3
    @test folded.donated_count == 0
    @test unfolded.linear_results == 71
    @test unfolded.preserved_args == 0
    @test folded.barrier_count > 0
    @test folded.barrier_count == unfolded.barrier_count
    @test folded.bf16_convert_count == unfolded.bf16_convert_count
    @test !occursin("convert_convert_float", folded_opts.optimization_passes)
    @test !occursin("convert_cancellation", folded_opts.optimization_passes)
    @test !occursin("convert_mul_convert", folded_opts.optimization_passes)
    @test reinterpret(UInt16, Array(folded_out)) ==
          reinterpret(UInt16, Array(unfolded_out)) ==
          reinterpret(UInt16, Array(first_pred)) ==
          reinterpret(UInt16, Array(second_pred))
    @test Bool(Reactant.to_number(folded_fin)) == Bool(Reactant.to_number(unfolded_fin))
    @test Bool(Reactant.to_number(folded_sub)) == Bool(Reactant.to_number(unfolded_sub))
    @test all(pair -> pair[1] === pair[2], zip(initial_buffers, final_buffers))
end

@testset "Should preserve read-only inputs while donating mutated state when Reactant compiles training" begin
    # Given: two identical BF16 AdamW32 training fixtures and folded vs unfolded compile options.
    backend = REACTANT_EXTENSION.ReactantComputeBackend("cpu")
    fixture = _train_test_fixture(:adamw32; seed = 41)
    freeze = OptimizerFreezeSelection(fixture.model)
    folded_state = _train_load_owner(backend, fixture)
    unfolded_state = _train_load_owner(backend, fixture)
    folded_batches, _ = _train_test_batches(folded_state)
    unfolded_batches, _ = _train_test_batches(unfolded_state)
    folded_entry, _ =
        Kamerton._compute_resolve_staged_batch(folded_state, folded_batches[1], 1)
    unfolded_entry, _ =
        Kamerton._compute_resolve_staged_batch(unfolded_state, unfolded_batches[1], 1)
    active_host = Kamerton._compute_active_cohort_mask(fixture.model, freeze)
    folded_opts =
        REACTANT_EXTENSION._reactant_compute_compile_options(; donate = true, sync = false)
    unfolded_opts = _unfolded_compute_compile_options(folded_opts)
    build_args(state, entry) = (
        backend,
        state.params,
        state.optimizer_state.moments,
        state.optimizer_state.first_beta_products,
        state.optimizer_state.second_beta_products,
        state.run_status,
        state.last_loss,
        entry.input,
        entry.target,
        Kamerton.backend_array(backend, active_host),
        state.optimizer_state.codebooks,
        state.specs,
        state.hyper,
        state.loss_kind,
        state.rms_epsilon,
    )
    folded_args = build_args(folded_state, folded_entry)
    unfolded_args = build_args(unfolded_state, unfolded_entry)
    input_buffer_start = Reactant.get_buffer(folded_entry.input)
    target_buffer_start = Reactant.get_buffer(folded_entry.target)

    # When: whole-step training compiles and executes one step under each pipeline.
    folded = _inspect_reactant_mlir(
        backend,
        Kamerton._compute_whole_step_kernel!,
        folded_args,
        folded_opts,
    )
    _compile_and_run_reactant(
        backend,
        Kamerton._compute_whole_step_kernel!,
        folded_args,
        folded_opts,
    )
    _compile_and_run_reactant(
        backend,
        Kamerton._compute_whole_step_kernel!,
        unfolded_args,
        unfolded_opts,
    )
    Kamerton._compute_synchronize_train_state(folded_state)
    Kamerton._compute_synchronize_train_state(unfolded_state)
    folded_params = map(
        arr -> reinterpret(UInt32, Array(arr)),
        Kamerton._compute_params_to_tuple(folded_state.params),
    )
    unfolded_params = map(
        arr -> reinterpret(UInt32, Array(arr)),
        Kamerton._compute_params_to_tuple(unfolded_state.params),
    )

    # Then: read-only inputs stay preserved, all 40 mutated tensors donate/alias, and outputs match.
    @test folded.linear_args == 45
    @test folded.preserved_args == 5
    @test folded.linear_results == 40
    @test folded.donated_count == 40
    @test folded.aliasing_output_count == 40
    @test Reactant.get_buffer(folded_entry.input) === input_buffer_start
    @test Reactant.get_buffer(folded_entry.target) === target_buffer_start
    @test folded_params == unfolded_params
    @test reinterpret(UInt32, Array(folded_state.last_loss)) ==
          reinterpret(UInt32, Array(unfolded_state.last_loss))
    @test Array(folded_state.run_status) == Array(unfolded_state.run_status) == Int64[1]
end

@testset "Should match raw BF16 words including signed zero and enforce load and input checks when prediction weights are pre-quantized" begin
    # Given: a BF16 Reactant prediction configuration, a seeded model, a signed-zero fixture, and invalid controls.
    backend = REACTANT_EXTENSION.ReactantComputeBackend("cpu")
    model = ModelConfiguration(;
        input_width = UInt64(4),
        model_width = UInt64(4),
        intermediate_width = UInt64(6),
        output_width = UInt64(3),
        block_count = UInt64(2),
        output_bias = true,
        rms_epsilon = 1.0f-5,
    )
    cfg = ConfigurationRecord(;
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = WorkloadConfiguration(;
            batch_size = UInt64(2),
            loss_identity = nothing,
        ),
        optimizer_configuration = nothing,
        execution_configuration = declared_reactant_test_execution(
            "reactant_project_owned_cpu_optimizer",
        ),
    )
    registry = initialize_parameters(model, test_initialization_input(47))
    host_f32 = Kamerton.compute_parameters_from_registry(model, registry)
    placed_f32 = Kamerton.compute_place_parameters(backend, host_f32)
    input_bf16 = Kamerton.compute_cast(
        Core.BFloat16,
        Float32[0.5 -0.25 0.75 -0.5; -0.125 0.375 -0.625 0.25],
    )
    input_dev = Kamerton.backend_array(backend, input_bf16)
    ref_step = Kamerton.backend_compile_step(backend, Kamerton._compute_prediction_kernel)

    # Signed-zero fixture: negative underflow product (-1e-25 * 1e-25 = -0.0) + (-0.0) bias produces -0.0 BF16 (0x8000).
    neg_zero_vals = Vector{Float32}[
        let name = entry.descriptor.name.canonical_name,
            count = Int(entry.descriptor.shape.checked_element_count)

            if name == "input_projection.weight"
                fill(1.0f0, count)
            elseif name == "final_normalization.normalization_scale"
                fill(1.0f-25, count)
            elseif name == "output_projection.weight"
                fill(-1.0f-25, count)
            elseif name == "output_projection.bias"
                fill(-0.0f0, count)
            else
                zeros(Float32, count)
            end
        end for entry in registry
    ]
    neg_zero_reg = Kamerton._parameter_registry_from_values(model, neg_zero_vals)
    neg_zero_in = fill(Core.BFloat16(1.0f0), 2, 4)

    # Replaced-weights registry (modifies output_projection.bias by +1.0f0).
    replaced_vals = Vector{Float32}[
        let vals = copy(reinterpret(Float32, collect(codeunits(entry.value_storage))))
            if entry.descriptor.name.canonical_name == "output_projection.bias"
                vals .+= 1.0f0
            end
            vals
        end for entry in registry
    ]
    replaced_reg = Kamerton._parameter_registry_from_values(model, replaced_vals)

    # BF16-overflowing finite FP32 parameter control (3.4f38 is finite in FP32, Inf in BF16).
    overflow_vals = Vector{Float32}[
        let vals = copy(reinterpret(Float32, collect(codeunits(entry.value_storage))))
            if entry.descriptor.name.canonical_name == "output_projection.weight"
                vals[1] = 3.4f38
            end
            vals
        end for entry in registry
    ]
    overflow_reg = Kamerton._parameter_registry_from_values(model, overflow_vals)

    # When: pre-quantized prediction owners execute alongside the FP32-master reference and refusal controls.
    owner = Kamerton.compute_load_prediction(backend, cfg, registry)
    owner_replaced = Kamerton.compute_load_prediction(backend, cfg, replaced_reg)
    owner_neg_zero = Kamerton.compute_load_prediction(backend, cfg, neg_zero_reg)
    pred = Kamerton.compute_predict!(owner, input_bf16)
    pred_replaced = Kamerton.compute_predict!(owner_replaced, input_bf16)
    pred_neg_zero = Kamerton.compute_predict!(owner_neg_zero, neg_zero_in)
    ref_out, _, _ = Kamerton.backend_execution_scope(backend) do
        ref_step(backend, placed_f32, input_dev, owner.rms_epsilon)
    end
    ref_neg_zero_f32 = Kamerton.compute_place_parameters(
        backend,
        Kamerton.compute_parameters_from_registry(model, neg_zero_reg),
    )
    ref_neg_zero_out, _, _ = Kamerton.backend_execution_scope(backend) do
        ref_step(
            backend,
            ref_neg_zero_f32,
            Kamerton.backend_array(backend, neg_zero_in),
            owner_neg_zero.rms_epsilon,
        )
    end
    overflow_err = captured_test_failure(
        () -> Kamerton.compute_load_prediction(backend, cfg, overflow_reg),
    )
    bad_input = copy(input_bf16)
    bad_input[1, 1] = Core.BFloat16(Inf32)
    input_err = captured_test_failure(() -> Kamerton.compute_predict!(owner, bad_input))
    train_owner = _train_load_owner(backend, _train_test_fixture(:adamw32; seed = 47))

    # Then: resident weights store BF16, raw words (including 0x8000) match, replacements diverge, and refusals hold.
    pred_tuple = Kamerton._compute_params_to_tuple(owner.params)
    f32_tuple = Kamerton._compute_params_to_tuple(placed_f32)
    @test all(arr -> eltype(arr) === Core.BFloat16, pred_tuple)
    @test sum(arr -> sizeof(eltype(arr)) * length(arr), pred_tuple) * 2 ==
          sum(arr -> sizeof(eltype(arr)) * length(arr), f32_tuple)
    @test reinterpret(UInt16, Array(pred)) == reinterpret(UInt16, Array(ref_out))
    @test reinterpret(UInt16, Array(owner_neg_zero.params.output_bias)) == fill(0x8000, 3)
    @test reinterpret(UInt16, Array(pred_neg_zero)) ==
          reinterpret(UInt16, Array(ref_neg_zero_out))
    @test Kamerton._prediction_prepared_identity(owner_replaced) !==
          Kamerton._prediction_prepared_identity(owner)
    @test reinterpret(UInt16, Array(pred_replaced)) != reinterpret(UInt16, Array(pred))
    @test overflow_err isa DataTypeError && overflow_err.code === :nonfinite_parameter
    @test input_err isa DataTypeError && input_err.code === :nonfinite_forward_input
    @test all(
        arr -> eltype(arr) === Float32,
        Kamerton._compute_params_to_tuple(train_owner.params),
    )
end
