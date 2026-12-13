# Unified resident ComputePredictionOwner parity, workspace-reuse, and fail-closed controls.

_prediction_test_execution(compute_dtype::Symbol) =
    cpu_blas_test_execution("default"; compute_dtype)

function _prediction_test_bias_fixture(compute_dtype::Symbol; batch_size::Int = 3)
    model = ModelConfiguration(
        input_width = 4,
        model_width = 8,
        intermediate_width = 16,
        block_count = 2,
        output_width = 3,
        output_bias = true,
        rms_epsilon = 1.0e-5,
    )
    cfg = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = model,
        workload_configuration = WorkloadConfiguration(
            batch_size = batch_size,
            loss_identity = nothing,
        ),
        optimizer_configuration = nothing,
        execution_configuration = _prediction_test_execution(compute_dtype),
    )
    params = initialize_parameters(model, test_initialization_input(97))
    x1 = Float32[
        ((r + 2 * c) % 7 - 3) * 0.25f0 for r = 1:batch_size, c = 1:Int(model.input_width)
    ]
    x2 = Float32[
        ((3 * r + c) % 5 - 2) * 0.375f0 for r = 1:batch_size, c = 1:Int(model.input_width)
    ]
    tv1 = native_tensor_view(
        x1;
        transform = NormalizedLayoutTransform((UInt8(0), UInt8(1)), (UInt64(1), UInt64(1))),
    )
    tv2 = native_tensor_view(
        x2;
        transform = NormalizedLayoutTransform((UInt8(0), UInt8(1)), (UInt64(1), UInt64(1))),
    )
    return (; configuration = cfg, parameters = params, inputs = (tv1, tv2))
end

function _prediction_raw_bits(arr::AbstractArray{Core.BFloat16})
    return reinterpret(UInt16, Array(arr))
end

function _prediction_raw_bits(arr::AbstractArray{Float32})
    return reinterpret(UInt32, Array(arr))
end

function _assert_prediction_owner_alloc_reuse(backend)
    for dtype in (:bf16, :fp32)
        model = ModelConfiguration(
            input_width = 16,
            model_width = 64,
            intermediate_width = 128,
            block_count = 3,
            output_width = 4,
            output_bias = true,
            rms_epsilon = 1.0e-5,
        )
        cfg = ConfigurationRecord(
            contract_id = CONFIGURATION_CONTRACT_ID,
            model_configuration = model,
            workload_configuration = WorkloadConfiguration(
                batch_size = 8,
                loss_identity = nothing,
            ),
            optimizer_configuration = nothing,
            execution_configuration = _prediction_test_execution(dtype),
        )
        params = initialize_parameters(model, test_initialization_input(131))
        owner = Kamerton.compute_load_prediction(backend, cfg, params)
        T = dtype === :bf16 ? Core.BFloat16 : Float32
        x_f32 = Float32[((r + c) % 9 - 4) * 0.125f0 for r = 1:8, c = 1:16]
        x_mat = Kamerton.compute_cast(T, x_f32)
        # Warm up JIT once, then verify steady-state prediction allocates only the tiny output matrix.
        first_out = Kamerton.compute_predict!(owner, x_mat)
        bytes = @allocated begin
            Kamerton.compute_predict!(owner, x_mat)
        end
        # Workspace intermediates alone exceed 120 KB; steady-state call must stay near the 64/128-byte output.
        @test bytes <= 4096
        @test size(first_out) == (8, 4)
        @test eltype(first_out) === T
    end
    return nothing
end

function _assert_prediction_owner_refusals(backend, owner, dtype::Symbol)
    T = dtype === :bf16 ? Core.BFloat16 : Float32
    cfg = owner.configuration
    model = cfg.model_configuration
    before_count = owner.completed_count

    loss_cfg = ConfigurationRecord(
        contract_id = cfg.contract_id,
        model_configuration = model,
        workload_configuration = WorkloadConfiguration(
            batch_size = 1,
            loss_identity = :mean_squared_error,
        ),
        optimizer_configuration = nothing,
        execution_configuration = cfg.execution_configuration,
    )
    opt_cfg = ConfigurationRecord(
        contract_id = cfg.contract_id,
        model_configuration = model,
        workload_configuration = cfg.workload_configuration,
        optimizer_configuration = OptimizerConfiguration(
            optimizer_variant = :adamw32,
            variant_payload = OptimizerVariantPayload(),
            learning_rate = 0.001,
            beta_one = 0.9,
            beta_two = 0.999,
            optimizer_epsilon = 1.0e-8,
            weight_decay = 0.0,
        ),
        execution_configuration = cfg.execution_configuration,
    )
    fp16_cfg = ConfigurationRecord(
        contract_id = cfg.contract_id,
        model_configuration = model,
        workload_configuration = cfg.workload_configuration,
        optimizer_configuration = nothing,
        execution_configuration = _prediction_test_execution(:fp16),
    )
    fixture = Kamerton._runner_prediction_support_fixture(cfg.execution_configuration)
    loss_err = captured_test_failure(
        () -> Kamerton.compute_load_prediction(backend, loss_cfg, fixture.parameters),
    )
    opt_err = captured_test_failure(
        () -> Kamerton.compute_load_prediction(backend, opt_cfg, fixture.parameters),
    )
    fp16_err = captured_test_failure(
        () -> Kamerton.compute_load_prediction(backend, fp16_cfg, fixture.parameters),
    )
    @test loss_err isa EngineError && loss_err.code === :invalid_forward_request
    @test opt_err isa EngineError && opt_err.code === :invalid_forward_request
    @test fp16_err isa CapabilityRefused

    nan_tv = native_tensor_view(
        reshape(Float32[NaN32, 1.0f0], 1, 2);
        transform = NormalizedLayoutTransform((UInt8(0), UInt8(1)), (UInt64(1), UInt64(1))),
    )
    wrong_shape = Kamerton.compute_cast(T, zeros(Float32, 2, 2))
    wrong_eltype =
        T === Float32 ? Kamerton.compute_cast(Core.BFloat16, zeros(Float32, 1, 2)) :
        zeros(Float32, 1, 2)
    overflow_in = Kamerton.compute_cast(T, reshape(Float32[3.0f38, 3.0f38], 1, 2))

    nan_err = captured_test_failure(() -> Kamerton.compute_predict!(owner, nan_tv))
    shape_err = captured_test_failure(() -> Kamerton.compute_predict!(owner, wrong_shape))
    eltype_err = captured_test_failure(() -> Kamerton.compute_predict!(owner, wrong_eltype))
    overflow_err =
        captured_test_failure(() -> Kamerton.compute_predict!(owner, overflow_in))
    @test nan_err isa DataTypeError
    @test shape_err isa OperatorError && shape_err.code === :invalid_shape
    @test eltype_err isa OperatorError && eltype_err.code === :unsupported_source_dtype
    @test overflow_err isa DataTypeError && overflow_err.code === :nonfinite_forward_output
    @test owner.completed_count == before_count
    return nothing
end

function assert_compute_prediction_owner_contract(
    backend;
    dtypes = (:bf16, :fp32),
    check_workspace_allocs::Bool = false,
)
    for dtype in dtypes
        T = dtype === :bf16 ? Core.BFloat16 : Float32
        fixture =
            Kamerton._runner_prediction_support_fixture(_prediction_test_execution(dtype))
        owner = Kamerton.compute_load_prediction(
            backend,
            fixture.configuration,
            fixture.parameters,
        )
        prepared = Kamerton._prediction_prepared_identity(owner)
        exec_id = owner.executable
        @test owner.completed_count == UInt64(0)
        @test fieldtype(typeof(owner), :executable) !== Any
        @test prepared === owner.params

        observed = Any[]
        for ordinal = 1:4
            idx = mod1(ordinal, 2)
            out = Kamerton.compute_predict!(owner, fixture.inputs[idx])
            @test owner.completed_count == UInt64(ordinal)
            @test Kamerton._prediction_prepared_identity(owner) === prepared
            @test owner.executable === exec_id
            @test !any(prev -> prev === out, observed)
            @test Tuple(Kamerton.compute_cast(Float32, vec(Array(out)))) ==
                  fixture.expected[idx]
            push!(observed, out)
        end
        _assert_prediction_owner_refusals(backend, owner, dtype)
        recovered = Kamerton.compute_predict!(owner, last(fixture.inputs))
        @test Tuple(Kamerton.compute_cast(Float32, vec(Array(recovered)))) ==
              last(fixture.expected)
        @test owner.completed_count == length(observed) + 1
        # Different array objects can still share storage: check every retained value after reuse.
        for (ordinal, retained) in enumerate(observed)
            expected = fixture.expected[mod1(ordinal, length(fixture.expected))]
            @test Tuple(Kamerton.compute_cast(Float32, vec(Array(retained)))) == expected
        end

        # Multi-block bias-enabled bit-exact parity against compute_graph_forward.
        bias_fix = _prediction_test_bias_fixture(dtype)
        bias_owner = Kamerton.compute_load_prediction(
            backend,
            bias_fix.configuration,
            bias_fix.parameters,
        )
        host_params = Kamerton.compute_parameters_from_registry(
            bias_fix.configuration.model_configuration,
            bias_fix.parameters,
        )
        placed_params = Kamerton.compute_place_parameters(backend, host_params)
        rms_eps = Float32(bias_fix.configuration.model_configuration.rms_epsilon)
        for tv in bias_fix.inputs
            out_tv = Kamerton.compute_predict!(bias_owner, tv)
            mat_in = Kamerton._compute_matrix_from_tensor_view(tv, T)
            out_mat = Kamerton.compute_predict!(bias_owner, mat_in)
            placed_in = Kamerton.backend_array(backend, mat_in)
            ref_fwd = Kamerton.backend_execution_scope(backend) do
                Kamerton.backend_compile_step(
                    backend,
                    (b, p, x, e) -> Kamerton.compute_graph_forward(b, p, x, e).output,
                )(
                    backend,
                    placed_params,
                    placed_in,
                    rms_eps,
                )
            end
            @test out_tv !== out_mat
            @test _prediction_raw_bits(out_tv) == _prediction_raw_bits(ref_fwd)
            @test _prediction_raw_bits(out_mat) == _prediction_raw_bits(ref_fwd)
        end
    end
    _assert_prediction_wrapped_registry_contract(backend; dtypes)
    check_workspace_allocs && _assert_prediction_owner_alloc_reuse(backend)
    return nothing
end

struct _WrappedPredictionEntry <: Kamerton.AbstractParameterRegistryEntry
    entry::ParameterRegistryEntry
end

Kamerton.parameter_registry_descriptor(e::_WrappedPredictionEntry) =
    Kamerton.parameter_registry_descriptor(e.entry)
Kamerton.parameter_values(e::_WrappedPredictionEntry) = Kamerton.parameter_values(e.entry)

struct _WrappedPredictionRegistry <:
       Kamerton.AbstractParameterRegistry{_WrappedPredictionEntry}
    model::ModelConfiguration
    entries::Vector{_WrappedPredictionEntry}
    generation::ParameterGenerationId
end

Base.size(r::_WrappedPredictionRegistry) = (length(r.entries),)
Base.IndexStyle(::Type{_WrappedPredictionRegistry}) = IndexLinear()
Base.getindex(r::_WrappedPredictionRegistry, i::Int) = r.entries[i]
Kamerton.parameter_registry_model(r::_WrappedPredictionRegistry) = r.model
Kamerton.parameter_registry_generation(r::_WrappedPredictionRegistry) = r.generation

struct _CountingPredictionBackend <: Kamerton.AbstractComputeBackend
    placements::Ref{Int}
    compiles::Ref{Int}
end

Kamerton.backend_uses_prediction_workspace(::_CountingPredictionBackend) = false
function Kamerton.backend_array(b::_CountingPredictionBackend, values::AbstractArray)
    b.placements[] += 1
    return copy(values)
end
function Kamerton.backend_prepare_step(
    b::_CountingPredictionBackend,
    step_fn,
    sample_args...;
    donate::Bool = false,
    sync::Bool = true,
)
    b.compiles[] += 1
    return step_fn
end
Kamerton.backend_gemm_f32_nt(
    ::_CountingPredictionBackend,
    left::AbstractMatrix,
    right::AbstractMatrix,
) = Kamerton.backend_gemm_f32_nt(Kamerton.cpu_blas_backend(), left, right)

function _wrap_prediction_registry(
    params::ParameterRegistry;
    model::ModelConfiguration = Kamerton.parameter_registry_model(params),
    entries = [_WrappedPredictionEntry(params[i]) for i in eachindex(params)],
)
    return _WrappedPredictionRegistry(
        model,
        entries,
        Kamerton.parameter_registry_generation(params),
    )
end

function _assert_prediction_wrapped_registry_contract(backend; dtypes = (:bf16, :fp32))
    dtype = first(dtypes)
    fixture = Kamerton._runner_prediction_support_fixture(_prediction_test_execution(dtype))
    wrapped = _wrap_prediction_registry(fixture.parameters)
    ref_owner =
        Kamerton.compute_load_prediction(backend, fixture.configuration, fixture.parameters)
    wrap_owner = Kamerton.compute_load_prediction(backend, fixture.configuration, wrapped)
    for inp in fixture.inputs
        @test _prediction_raw_bits(Kamerton.compute_predict!(wrap_owner, inp)) ==
              _prediction_raw_bits(Kamerton.compute_predict!(ref_owner, inp))
    end

    # Counting non-workspace backend verifies mismatched wrapped registries refuse BEFORE any placement/compile.
    counting = _CountingPredictionBackend(Ref(0), Ref(0))
    ok_owner = Kamerton.compute_load_prediction(counting, fixture.configuration, wrapped)
    @test counting.placements[] > 0 && counting.compiles[] == 1
    @test _prediction_raw_bits(Kamerton.compute_predict!(ok_owner, fixture.inputs[1])) ==
          _prediction_raw_bits(Kamerton.compute_predict!(ref_owner, fixture.inputs[1]))

    base_model = fixture.configuration.model_configuration
    other_model = ModelConfiguration(
        input_width = base_model.input_width,
        model_width = base_model.model_width,
        intermediate_width = base_model.intermediate_width,
        block_count = base_model.block_count,
        output_width = base_model.output_width,
        output_bias = !base_model.output_bias,
        rms_epsilon = base_model.rms_epsilon,
    )
    all_entries = [
        _WrappedPredictionEntry(fixture.parameters[i]) for
        i in eachindex(fixture.parameters)
    ]
    bad_registries = (
        _wrap_prediction_registry(fixture.parameters; model = other_model),
        _wrap_prediction_registry(fixture.parameters; entries = all_entries[1:(end-1)]),
        _wrap_prediction_registry(
            fixture.parameters;
            entries = vcat([all_entries[2], all_entries[1]], all_entries[3:end]),
        ),
    )
    for bad in bad_registries
        counting.placements[] = 0
        counting.compiles[] = 0
        err = captured_test_failure(
            () ->
                Kamerton.compute_load_prediction(counting, fixture.configuration, bad),
        )
        @test err isa EngineError && err.code === :parameter_inventory_mismatch
        @test counting.placements[] == 0 && counting.compiles[] == 0
    end
    return nothing
end
