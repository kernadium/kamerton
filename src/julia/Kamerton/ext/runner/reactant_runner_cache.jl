function _reactant_compute_cached_forward_kernel(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    input::AbstractMatrix,
    target::Union{Nothing,AbstractMatrix},
    loss_kind,
    rms_epsilon::Float32,
)
    inputs_ok =
        Kamerton.compute_all_finite(input) &
        Kamerton._compute_model_params_all_finite(params)
    fwd = Kamerton.compute_graph_forward_with_cache(backend, params, input, rms_epsilon)
    cache_ok = _reactant_all_cache_finite(fwd.cache)
    sub_ok = _reactant_compute_subnormal_status(
        Kamerton.compute_scalar_type(fwd.output),
        fwd.output,
    )
    if target === nothing || loss_kind === nothing
        return fwd.cache, nothing, inputs_ok & cache_ok, sub_ok
    end
    target_ok = Kamerton.compute_all_finite(target)
    loss = Kamerton._compute_loss_from_output(fwd.output, target, loss_kind::Val)
    return fwd.cache, fill(loss), inputs_ok & target_ok & cache_ok & isfinite(loss), sub_ok
end

"""Explicit native retained-array inventory using the unified compute forward-with-cache."""
function _reactant_runner_cached_forward_products(configuration, sources)
    staged = _reactant_compute_admit_and_stage(configuration, sources)
    ctx, ops = staged.ctx, staged.ops
    params_d, input_d, target_d = staged.params_d, staged.input_d, staged.target_d
    step_fn =
        Kamerton.backend_compile_step(ctx.backend, _reactant_compute_cached_forward_kernel)
    cache_d, loss_d, finite_ok, subnormal_ok =
        Kamerton.backend_execution_scope(ctx.backend) do
            step_fn(
                ctx.backend,
                params_d,
                input_d,
                target_d,
                ops.loss_kind,
                ops.rms_epsilon,
            )
        end
    _reactant_verify_device_value((cache_d, loss_d), ctx.client, ctx.hardware_ordinal)
    Kamerton._require_compute_status(
        ctx.backend,
        finite_ok,
        subnormal_ok;
        finite_message = "Reactant cached forward produced a non-finite activation or loss",
    )
    host_cache = Kamerton.compute_activation_cache_to_host(ctx.backend, cache_d)
    records = Kamerton.compute_activation_cache_records(host_cache; include_aliases = false)
    loss =
        loss_d === nothing ? nothing :
        Kamerton._compute_scalar_loss_record(
            Float32(only(Kamerton.backend_to_host(ctx.backend, loss_d))),
        )
    return Kamerton._runner_retained_device_cache_products(
        sources.parameters,
        records,
        sources.owned_runtime;
        schema = "kamerton.julia_reactant_cache/v1",
        loss,
        toolchain = _reactant_runtime_toolchain(
            ctx.observation,
            sources.owned_runtime.failure,
        ),
    )
end

function _reactant_attach_cached_backward_capture(
    ctx,
    products,
    bwd,
    authority,
    sources,
    capture_groups::Tuple,
)
    isempty(capture_groups) && return products
    anchor = Kamerton._runner_cached_backward_anchor(
        authority,
        sources.parameters;
        batch_identity = authority.metadata["batch_identity"],
        capture_numeric_trace = false,
    )
    return merge(
        products,
        (;
            diagnostic_capture_bytes = _reactant_pack_compute_capture(
                ctx,
                capture_groups,
                bwd,
                anchor,
                sources.owned_runtime,
            )
        ),
    )
end

function _reactant_stage_cached_backward_inputs(configuration, sources, authority)
    core = Kamerton
    _reactant_bfloat16_graph_execution_fields_match(
        configuration.execution_configuration,
        _runner_reactant_training_fields_match,
    ) || throw(core.CapabilityRefused("reactant_graph_compute_dtype_unsupported"))
    core._runner_restore_device_cache_views(
        authority,
        sources.owned_runtime;
        schema = "kamerton.julia_reactant_cache/v1",
        digest_message = "Reactant retained inventory digest differs",
    )
    ctx = _reactant_compute_observe_target(configuration)
    toolchain = _reactant_runtime_toolchain(ctx.observation, sources.owned_runtime.failure)
    core._runner_require_cache_producer_match(
        authority,
        sources.owned_runtime.cache_producer(toolchain),
        "Reactant cache requires its exact original producer/build";
        mismatch = sources.owned_runtime.producer_mismatch,
    )
    host = core._runner_prepare_cached_backward_host(
        configuration,
        sources,
        authority;
        include_aliases = false,
    )
    params_d = core.compute_place_parameters(ctx.backend, host.host_params)
    cache_d = core.compute_place_activation_cache(ctx.backend, host.host_cache)
    target_d = core.backend_array(ctx.backend, host.target_host)
    _reactant_verify_device_value(
        (params_d, cache_d, target_d),
        ctx.client,
        ctx.hardware_ordinal,
    )
    return (; ctx, toolchain, params_d, cache_d, target_d, loss_kind = host.loss_kind)
end

function _reactant_compute_cached_backward_products(
    configuration,
    sources;
    capture_groups::Tuple = (),
)
    core = Kamerton
    authority = sources.cache
    staged = _reactant_stage_cached_backward_inputs(configuration, sources, authority)
    (; ctx, toolchain, params_d, cache_d, target_d, loss_kind) = staged
    bwd = try
        isempty(capture_groups) ?
        core.compute_graph_backward_from_cache(
            ctx.backend,
            params_d,
            cache_d,
            target_d,
            loss_kind,
        ) :
        _reactant_execute_cached_backward_capture(
            ctx.backend,
            params_d,
            cache_d,
            target_d,
            loss_kind,
        )
    finally
        sources.cache_authority_consumed[] = true
    end
    _reactant_verify_device_value(
        (bwd.loss, bwd.input_gradient, bwd.param_gradients),
        ctx.client,
        ctx.hardware_ordinal,
    )
    records = core._compute_backward_records(
        configuration,
        core.backend_to_host(ctx.backend, bwd.input_gradient),
        Float32(only(core.backend_to_host(ctx.backend, bwd.loss))),
        core.compute_parameters_to_host(ctx.backend, bwd.param_gradients),
    )
    products = (;
        records...,
        source_parameter_generation_id = sources.parameters.parameter_generation_id.value,
        toolchain,
    )
    return _reactant_attach_cached_backward_capture(
        ctx,
        products,
        bwd,
        authority,
        sources,
        capture_groups,
    )
end

function _reactant_runner_cached_backward_products(configuration, sources)
    groups = sources.owned_runtime.capture_groups()
    return _reactant_compute_cached_backward_products(
        configuration,
        sources;
        capture_groups = groups,
    )
end
