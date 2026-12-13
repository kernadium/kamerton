function _reactant_runtime_toolchain(observation, failure)
    framework = (
        ("Reactant.jl", string(Base.pkgversion(Reactant))),
        ("Reactant_jll", string(Base.pkgversion(Reactant.Reactant_jll))),
    )
    observation.scheme == Kamerton._RUNNER_HOST_TARGET_SCHEME && return framework
    observation.runtime_version > 0 || throw(
        failure(
            :snapshot_binding_failed,
            "the executing HIP runtime version was not observed",
        ),
    )
    # Every ROCm result names its XLA autotune level and why.
    return (
        framework...,
        ("hip_runtime", string(observation.runtime_version)),
        _reactant_autotune_toolchain()...,
    )
end

function _reactant_graph_diagnostic_record(
    name::String,
    allocation::AbstractArray{Storage,Rank},
    shape::Tuple{Vararg{UInt64}},
) where {Storage<:Union{Float32,Core.BFloat16},Rank}
    size(allocation) == _reactant_graph_native_dimensions(shape) || throw(
        Kamerton.EngineError(
            :stale_or_missing_cache,
            "Reactant graph diagnostic source shape is stale",
        ),
    )
    _reactant_graph_device_storage(allocation) isa Reactant.ConcreteRArray{Storage} ||
        throw(
            Kamerton.EngineError(
                :stale_or_missing_cache,
                "Reactant graph diagnostic source is not device-owned",
            ),
        )
    host_array = Array(allocation)
    # TensorPack coordinates are row-major; Julia/Reactant logical arrays are
    # column-major. This reorders the one explicit readback, not the device math.
    host_values =
        Rank < 2 ? vec(host_array) :
        vec(permutedims(host_array, ntuple(axis -> Rank - axis + 1, Rank)))
    all(isfinite, host_values) || throw(
        Kamerton.DataTypeError(
            "Reactant graph diagnostic source contains a non-finite value",
        ),
    )
    return Kamerton.TensorRecord(
        name = name,
        dtype = Storage === Float32 ? Kamerton.FP32 : Kamerton.BF16,
        shape = shape,
        payload = collect(reinterpret(UInt8, host_values)),
    )
end

"""Bind an authenticated ReactantComputeBackend to the physically observed device target."""
function _reactant_compute_observe_target(configuration::Kamerton.ConfigurationRecord)
    execution = configuration.execution_configuration
    backend_name = _runner_reactant_backend(execution)
    client = _require_reactant_optimizer_backend(backend_name)
    backend = ReactantComputeBackend(backend_name)
    probe = Kamerton.backend_array(backend, Float32[1.5f0])
    observation = _reactant_executed_target_observation(
        probe,
        client,
        execution.device_id,
        _runner_reactant_cpu_target_join,
    )
    _reactant_runner_admit_training_target(execution, backend_name, observation)
    return (;
        backend,
        client,
        observation,
        hardware_ordinal = observation.pjrt_local_hardware_id,
    )
end

_reactant_verify_device_value(
    value::Reactant.ConcreteRArray,
    client,
    hardware_ordinal::Int,
) = _require_reactant_observed_device(value, client, hardware_ordinal)

function _reactant_verify_device_value(
    value::Reactant.ConcreteRNumber,
    client,
    hardware_ordinal::Int,
)
    device = Reactant.XLA.device(value)
    Reactant.XLA.client(value) == client &&
    device !== nothing &&
    Reactant.XLA.is_addressable(device) &&
    Reactant.XLA.client(device) == client &&
    Reactant.XLA.get_local_hardware_id(device) == hardware_ordinal ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    return nothing
end

_reactant_verify_device_value(value::Tuple, client, hardware_ordinal::Int) =
    foreach(v -> _reactant_verify_device_value(v, client, hardware_ordinal), value)

_reactant_verify_device_value(value::NamedTuple, client, hardware_ordinal::Int) =
    foreach(v -> _reactant_verify_device_value(v, client, hardware_ordinal), values(value))

function _reactant_verify_device_value(value, client, hardware_ordinal::Int)
    T = typeof(value)
    if isstructtype(T) && !isprimitivetype(T) && fieldcount(T) > 0
        for idx = 1:fieldcount(T)
            _reactant_verify_device_value(getfield(value, idx), client, hardware_ordinal)
        end
    end
    return nothing
end

function _reactant_compute_stage_graph_operands(
    ctx,
    configuration::Kamerton.ConfigurationRecord,
    sources,
)
    ops = Kamerton._compute_prepare_graph_operands(
        configuration,
        sources.parameters,
        sources.input,
        sources.target,
    )
    params_d = Kamerton.compute_place_parameters(ctx.backend, ops.host_params)
    input_d = Kamerton.backend_array(ctx.backend, ops.input_host)
    target_d =
        ops.target_host === nothing ? nothing :
        Kamerton.backend_array(ctx.backend, ops.target_host)
    _reactant_verify_device_value(
        (params_d, input_d, target_d),
        ctx.client,
        ctx.hardware_ordinal,
    )
    return (; ctx, ops, params_d, input_d, target_d)
end

function _reactant_compute_admit_and_stage(
    configuration::Kamerton.ConfigurationRecord,
    sources,
)
    _reactant_bfloat16_graph_execution_fields_match(
        configuration.execution_configuration,
        _runner_reactant_training_fields_match,
    ) || throw(Kamerton.CapabilityRefused("reactant_graph_compute_dtype_unsupported"))
    return _reactant_compute_stage_graph_operands(
        _reactant_compute_observe_target(configuration),
        configuration,
        sources,
    )
end

function _reactant_compute_forward_values(ctx, configuration, sources)
    staged = _reactant_compute_stage_graph_operands(ctx, configuration, sources)
    ops, params_d, input_d, target_d =
        staged.ops, staged.params_d, staged.input_d, staged.target_d
    loss_kind = ops.loss_kind
    output, loss, finite_ok, subnormal_ok = if target_d === nothing || loss_kind === nothing
        step_fn = Kamerton.backend_compile_step(
            ctx.backend,
            Kamerton._compute_prediction_kernel,
        )
        out, fin, sub = Kamerton.backend_execution_scope(ctx.backend) do
            step_fn(ctx.backend, params_d, input_d, ops.rms_epsilon)
        end
        (out, nothing, fin, sub)
    else
        step_fn = Kamerton.backend_compile_step(
            ctx.backend,
            Kamerton._compute_forward_loss_kernel,
        )
        Kamerton.backend_execution_scope(ctx.backend) do
            step_fn(ctx.backend, params_d, input_d, target_d, loss_kind, ops.rms_epsilon)
        end
    end
    _reactant_verify_device_value((output, loss), ctx.client, ctx.hardware_ordinal)
    Kamerton._require_compute_status(ctx.backend, finite_ok, subnormal_ok)
    return (; output, loss)
end

"""Private ordinary-forward products; caller retains shared admission and publication."""
function _reactant_runner_forward_products(
    configuration::Kamerton.ConfigurationRecord,
    sources,
)
    _reactant_bfloat16_graph_execution_fields_match(
        configuration.execution_configuration,
        _runner_reactant_training_fields_match,
    ) || throw(Kamerton.CapabilityRefused("reactant_graph_compute_dtype_unsupported"))
    workload = configuration.workload_configuration::Kamerton.WorkloadConfiguration
    ctx = _reactant_compute_observe_target(configuration)
    if sources.target === nothing &&
       workload.loss_identity === nothing &&
       configuration.optimizer_configuration === nothing &&
       Kamerton._julia_matching_execution_declaration(
           configuration.execution_configuration,
           (:reactant, :reactant_cpu),
       ) !== nothing
        owner =
            Kamerton.compute_load_prediction(ctx.backend, configuration, sources.parameters)
        _reactant_verify_device_value(owner.params, ctx.client, ctx.hardware_ordinal)
        output = Kamerton.compute_predict!(owner, sources.input)
        _reactant_verify_device_value(output, ctx.client, ctx.hardware_ordinal)
        return (; result = (; output, loss = nothing), observation = ctx.observation)
    end
    return (;
        result = _reactant_compute_forward_values(ctx, configuration, sources),
        observation = ctx.observation,
    )
end

function _reactant_runner_forward_outputs(
    output_names::Tuple,
    configuration::Kamerton.ConfigurationRecord,
    sources,
)
    products = _reactant_runner_forward_products(configuration, sources)
    records = Kamerton._runner_forward_output_records(
        output_names,
        configuration,
        products.result,
        _reactant_graph_diagnostic_record,
    )
    # Retain the physical facts for the eventual ordinary evidence join. This
    # private product is not a capability record or a successful runner report.
    return (; records, observation = products.observation)
end
