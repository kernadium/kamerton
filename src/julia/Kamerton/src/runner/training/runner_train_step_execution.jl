


function _runner_native_train_step_execution_products(
    executor::AbstractRunnerExecutor,
    request,
    configuration,
    artifacts,
    admitted,
    facts;
    capture_preparation::Bool = false,
)
    sources = (; artifacts, admitted)
    if haskey(artifacts, "diagnostic_capture_selection")
        capture_preparation || _runner_forward_not_implemented(
            "train-step diagnostic-capture variants are not activated",
        )
        groups = _runner_capture_selection(
            _runner_bytes(artifacts["diagnostic_capture_selection"].bytes),
        )
        sources = merge(sources, (; diagnostic_capture_groups = groups))
    end
    products = _runner_native_training_products(executor, request, configuration, sources)
    _runner_require_backward_products(configuration, products)
    products.source_parameter_generation_id ==
    admitted.parameters.parameter_generation_id.value || throw(
        RunnerError(
            :snapshot_binding_failed,
            "native train-step changed its source generation",
        ),
    )
    output = products.output
    workload = configuration.workload_configuration
    output.name == "output" &&
    output.dtype === BF16 &&
    output.shape == (workload.batch_size, configuration.model_configuration.output_width) ||
        throw(
            RunnerError(
                :backward_products_invalid,
                "native train-step output inventory differs",
            ),
        )
    route = _runner_backward_route(executor)
    producer = _runner_producer_identity(
        _runner_producer_family(route),
        route,
        facts.source,
        facts.locks,
        products.toolchain,
    )
    return _runner_pack_train_step(
        request,
        configuration,
        artifacts,
        admitted,
        products.candidate,
        write_tensor_pack((output,)),
        write_tensor_pack(products.backward_records),
        write_tensor_pack(products.gradient_records),
        (; producer, versions = facts.versions),
        diagnostic_capture_bytes = hasproperty(products, :diagnostic_capture_bytes) ?
                                   products.diagnostic_capture_bytes : nothing,
    )
end

function _runner_execute_train_step(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    inputs::Tuple,
)
    try
        configuration = _runner_admit_train_step(
            executor,
            request,
            _runner_train_step_configuration(request),
        )
        artifacts = Dict(
            artifact.reference.name => artifact for
            artifact in _authenticate_dispatch_inputs(request, inputs)
        )
        admitted = _runner_train_step_state(configuration, artifacts)
        # Source, lock and decision facts bind before numerical work; a missing binding wastes no compute.
        facts = (
            source = _runner_source_context(),
            locks = _runner_dependency_locks(_runner_backward_route(executor)),
            versions = _runner_consumed_versions(),
        )
        outputs, snapshot, evidence = _runner_train_step_execution_products(
            executor,
            request,
            configuration,
            artifacts,
            admitted,
            facts,
        )
        return _runner_train_step_result(
            request,
            outputs,
            snapshot,
            evidence,
            admitted.descriptor.configuration_sha,
        )
    catch error
        return _runner_train_step_failure(request, error)
    end
end

function _compute_scalar_loss_record(loss::Float32)
    payload = UInt8[]
    _append_u32!(payload, reinterpret(UInt32, loss))
    return TensorRecord(; name = "loss", dtype = FP32, shape = (), payload)
end

function _compute_graph_operand_matrices(
    ::Type{T},
    model::ModelConfiguration,
    workload::WorkloadConfiguration,
    checked_input::TensorView{Float32,2},
    target::Union{Nothing,TensorView},
) where {T<:_COMPUTE_SCALAR}
    input_host = _compute_matrix_from_tensor_view(checked_input, T)
    compute_all_finite(input_host) || throw(
        DataTypeError(
            :nonfinite_forward_input,
            "compute graph input contains a non-finite value",
        ),
    )
    target_host =
        target === nothing ? nothing :
        _compute_target_matrix_from_tensor_view(model, workload, target, T)
    if target_host !== nothing && !compute_all_finite(target_host)
        throw(
            DataTypeError(
                :nonfinite_forward_target,
                "compute graph target contains a non-finite value",
            ),
        )
    end
    return input_host, target_host
end

function _compute_prepare_graph_operands(
    configuration::ConfigurationRecord,
    parameters::AbstractParameterRegistry,
    input::TensorView,
    target::Union{Nothing,TensorView} = nothing,
)
    model = configuration.model_configuration
    workload = configuration.workload_configuration::WorkloadConfiguration
    _require_graph_parameter_inventory(model, parameters)
    checked_input = _require_graph_input(model, workload, input)::TensorView{Float32,2}
    (target === nothing) == (workload.loss_identity === nothing) || throw(
        EngineError(
            :invalid_forward_request,
            "compute graph target and declared loss must agree",
        ),
    )
    target === nothing || _require_graph_target(model, workload, target)
    host_params = compute_parameters_from_registry(model, parameters)
    _compute_model_params_all_finite(host_params) || throw(
        DataTypeError(
            :nonfinite_parameter,
            "compute graph parameters contain a non-finite value",
        ),
    )
    dtype = configuration.execution_configuration.compute_dtype
    input_host, target_host = if dtype === :bf16
        _compute_graph_operand_matrices(Core.BFloat16, model, workload, checked_input, target)
    elseif dtype === :fp32
        _compute_graph_operand_matrices(Float32, model, workload, checked_input, target)
    else
        throw(CapabilityRefused("compute_prediction_compute_dtype_unsupported"))
    end
    loss_kind =
        workload.loss_identity === nothing ? nothing :
        _compute_loss_kind_from_configuration(configuration)
    return (;
        host_params,
        input_host,
        target_host,
        loss_kind,
        rms_epsilon = Float32(model.rms_epsilon),
    )
end

function _compute_backward_records(
    configuration::ConfigurationRecord,
    input_gradient::AbstractMatrix,
    loss::Float32,
    param_gradients,
)
    return (;
        backward_records = (
            _compute_cache_encode("input_gradient", input_gradient),
            _compute_scalar_loss_record(loss),
        ),
        gradient_records = compute_gradient_records(
            configuration.model_configuration,
            param_gradients,
        ),
    )
end

function _compute_apply_candidate(
    backend::AbstractComputeBackend,
    configuration::ConfigurationRecord,
    parameters::ParameterRegistry,
    gradients::GradientRegistry,
    input_sha256::String,
    target_sha256::String,
    state::OptimizerStateAndLedger,
    initialization::InitializationRecord,
    freeze::OptimizerFreezeSelection;
    last_reset_event = nothing,
)
    model = configuration.model_configuration
    opt_cfg = _compute_require_training_optimizer_config(configuration)
    snapshot = _snapshot_gradients(model, parameters, gradients)
    request = _native_optimizer_request(
        configuration,
        parameters,
        gradients,
        _optimizer_gradient_sha256(parameters, snapshot),
        input_sha256,
        target_sha256,
        state,
        initialization,
        freeze;
        last_reset_event,
    )
    step = backend_execution_scope(backend) do
        compute_apply_optimizer_step(backend, model, opt_cfg, request)
    end
    return (;
        parameter_registry = step.parameter_registry,
        state_and_ledger = OptimizerStateAndLedger(
            step.optimizer_state,
            state.neuron_reset_generation_ledger,
        ),
    )
end

function _compute_reset_candidate(
    backend::AbstractComputeBackend,
    configuration::ConfigurationRecord,
    admitted,
    reset_request::OptimizerResetRequest,
)
    model = configuration.model_configuration
    opt_cfg = _compute_require_training_optimizer_config(configuration)
    _native_reset_history(
        configuration,
        admitted.initialization,
        admitted.state.neuron_reset_generation_ledger,
        opt_cfg.optimizer_variant,
        admitted.history,
    )
    _uses_blockwise_q8(opt_cfg.optimizer_variant, model) &&
        _require_blockwise_q8_supported(backend)
    gen = parameter_registry_generation(admitted.parameters)
    flat_params = Tuple(
        backend_array(backend, Vector{Float32}(parameter_values(entry))) for
        entry in admitted.parameters
    )
    placed_state = compute_place_optimizer_state(
        backend,
        model,
        opt_cfg,
        gen,
        admitted.state.optimizer_state,
        admitted.state.neuron_reset_generation_ledger;
        last_reset_event = admitted.history,
    )
    return backend_execution_scope(backend) do
        compute_reset_neurons(
            backend,
            model,
            opt_cfg,
            reset_request.authorities.configuration_sha256,
            flat_params,
            placed_state,
            reset_request.selected_coordinates,
            reset_request.authorities,
            _InitializationResetMaterialProvider(configuration, admitted.initialization),
        )
    end
end
