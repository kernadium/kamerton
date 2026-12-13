function _reactant_collect_compute_capture_group!(allocations, group, raw, owned_runtime)
    if group == "output_gradient"
        allocations["output_gradient"] = raw.output_gradient
    elseif group == "per_sample_losses"
        allocations["per_sample_loss"] = raw.per_sample_losses
    elseif group == "gated_activation_gradients"
        for (index, arr) in enumerate(raw.gated_activation_gradients)
            allocations[Kamerton._block_prefix(index-1)*"gated_activation_gradient"] = arr
        end
    elseif group == "layer_activation_gradients"
        for (index, arr) in enumerate(raw.layer_activation_gradients)
            allocations["layers."*lpad(string(index-1), 8, '0')*".activation_gradient"] =
                arr
        end
    else
        throw(
            owned_runtime.failure(
                :invalid_capture_encoding,
                "unsupported diagnostic capture group: " * String(group),
            ),
        )
    end
    return nothing
end

function _reactant_pack_compute_capture(ctx, groups, raw, anchor, owned_runtime)
    core = Kamerton
    allocations = Dict{String,Any}()
    for group in groups
        _reactant_collect_compute_capture_group!(allocations, group, raw, owned_runtime)
    end
    plan = owned_runtime.capture_plan(groups)
    Set(keys(allocations)) == Set(first(row) for row in plan) || throw(
        owned_runtime.failure(
            :invalid_capture_encoding,
            "selected native capture inventory differs",
        ),
    )
    records = Tuple(
        begin
            arr = allocations[name]
            _reactant_verify_device_value(arr, ctx.client, ctx.hardware_ordinal)
            core._compute_cache_encode(name, core.backend_to_host(ctx.backend, arr))
        end for (name, _, _) in plan
    )
    return owned_runtime.capture_pack(groups, records, anchor)
end

function _reactant_compute_backward_products(
    configuration::Kamerton.ConfigurationRecord,
    sources;
    capture_groups::Tuple = (),
)
    core = Kamerton
    staged = _reactant_compute_admit_and_stage(configuration, sources)
    ctx, ops = staged.ctx, staged.ops
    target_d = staged.target_d
    loss_kind = ops.loss_kind
    (target_d === nothing || loss_kind === nothing) &&
        throw(core.ConfigurationError("backward requires a configured target and loss"))
    bwd = if isempty(capture_groups)
        core.compute_graph_backward(
            ctx.backend,
            staged.params_d,
            staged.input_d,
            target_d,
            loss_kind,
            ops.rms_epsilon,
        )
    else
        _reactant_execute_forward_backward_capture(
            ctx.backend,
            staged.params_d,
            staged.input_d,
            target_d,
            loss_kind,
            ops.rms_epsilon,
        )
    end
    _reactant_verify_device_value(
        (bwd.loss, bwd.input_gradient, bwd.param_gradients),
        ctx.client,
        ctx.hardware_ordinal,
    )
    host_loss = Float32(only(core.backend_to_host(ctx.backend, bwd.loss)))
    host_ig = core.backend_to_host(ctx.backend, bwd.input_gradient)
    host_grads = core.compute_parameters_to_host(ctx.backend, bwd.param_gradients)
    records = core._compute_backward_records(configuration, host_ig, host_loss, host_grads)
    products = (;
        records...,
        source_parameter_generation_id = sources.parameters.parameter_generation_id.value,
        toolchain = _reactant_runtime_toolchain(
            ctx.observation,
            sources.owned_runtime.failure,
        ),
        observation = ctx.observation,
    )
    isempty(capture_groups) && return products
    _reactant_verify_device_value(bwd.cache, ctx.client, ctx.hardware_ordinal)
    host_cache = core.compute_activation_cache_to_host(ctx.backend, bwd.cache)
    cache_records =
        core.compute_activation_cache_records(host_cache; include_aliases = false)
    anchor = (
        batch_identity = sources.owned_runtime.backward_batch_identity,
        cache_integrity_digest = core.compute_activation_cache_digest(cache_records),
        parameter_generation_id = sources.parameters.parameter_generation_id.value,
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

"""Graph-only backward: private request-local cache, never an exported cache input/output."""
function _reactant_runner_backward_products(
    configuration::Kamerton.ConfigurationRecord,
    sources,
)
    groups = sources.owned_runtime.capture_groups()
    workload = configuration.workload_configuration::Kamerton.WorkloadConfiguration
    workload.loss_identity !== nothing && sources.target !== nothing || throw(
        Kamerton.EngineError(:missing_loss, "Reactant backward requires its paired target"),
    )
    return _reactant_compute_backward_products(
        configuration,
        sources;
        capture_groups = groups,
    )
end
