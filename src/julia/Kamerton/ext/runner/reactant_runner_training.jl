"""Runner-owned execution/target admission passed into the private training adapter."""
function _reactant_runner_admit_training_target(execution, backend, observation)
    backend == _runner_reactant_backend(execution) ||
        throw(Kamerton.CapabilityRefused("reactant_backend_substituted"))
    expected_target =
        backend == "cpu" ? Kamerton._runner_host_target_value() : execution.device_id
    expected_scheme =
        backend == "cpu" ? Kamerton._RUNNER_HOST_TARGET_SCHEME :
        Kamerton._RUNNER_DEVICE_TARGET_SCHEME
    observation.scheme == expected_scheme ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    observation.value == expected_target ||
        throw(Kamerton.CapabilityRefused("target_identity_not_observed"))
    return nothing
end

function _reactant_runner_execution_scope(operation, execution)
    backend = _runner_reactant_backend(execution)
    return Base.ScopedValues.with(
        operation,
        _REACTANT_SUBNORMAL_PROBE_REQUIRED => (backend != "cpu"),
    )
end

"""Adapt the existing numerical products to the family runner's post-admission native port."""
function _reactant_runner_native_products(verb::String, configuration, sources)
    return _reactant_runner_execution_scope(configuration.execution_configuration) do
        if verb == "forward"
            hasproperty(sources, :forward_count) &&
                return _reactant_runner_forward_sequence(configuration, sources)
            hasproperty(sources, :retain_cache) &&
                sources.retain_cache &&
                return _reactant_runner_cached_forward_products(configuration, sources)
            return _reactant_runner_forward_outputs(
                sources.output_names,
                configuration,
                sources,
            ).records
        end
        verb == "backward-from-cache" &&
            return _reactant_runner_cached_backward_products(configuration, sources)
        verb == "backward" &&
            return _reactant_runner_backward_products(configuration, sources)
        products = _reactant_runner_training_products(verb, configuration, sources)
        return verb in ("apply-optimizer", "reset-neurons") ? products.candidate : products
    end
end

function _reactant_apply_and_commit_train_step!(
    params::Kamerton.ComputeModelParameters,
    grad_params::Kamerton.ComputeModelParameters,
    moments::Tuple,
    first_bp::AbstractVector,
    second_bp::AbstractVector,
    active_cohorts::AbstractVector,
    codebooks::Kamerton._ComputeQ8Codebooks,
    specs::Tuple,
    hyper::Kamerton._ComputeOptimizerHyperparameters,
    pre_finite_ok,
    subnormal_ok,
)
    param_tuple = Kamerton._compute_params_to_tuple(params)
    grad_tuple = Kamerton._compute_params_to_tuple(grad_params)
    cand_params, cand_moments, cand_bp1, cand_bp2, opt_ok =
        Kamerton._compute_whole_model_optimizer_step(
            param_tuple,
            grad_tuple,
            moments,
            first_bp,
            second_bp,
            active_cohorts,
            codebooks,
            specs,
            hyper,
        )
    finite_ok = pre_finite_ok & opt_ok
    Kamerton._compute_commit_optimizer_state!(
        finite_ok & subnormal_ok,
        param_tuple,
        cand_params,
        moments,
        cand_moments,
        first_bp,
        cand_bp1,
        second_bp,
        cand_bp2,
    )
    return finite_ok, subnormal_ok
end

function _reactant_compute_train_step_kernel!(
    backend::ReactantComputeBackend,
    params::Kamerton.ComputeModelParameters,
    moments::Tuple,
    first_bp::AbstractVector,
    second_bp::AbstractVector,
    input::AbstractMatrix,
    target::AbstractMatrix,
    active_cohorts::AbstractVector,
    codebooks::Kamerton._ComputeQ8Codebooks,
    specs::Tuple,
    hyper::Kamerton._ComputeOptimizerHyperparameters,
    loss_kind::Val,
    rms_epsilon::Float32,
    ::Val{Capture},
) where {Capture}
    if Capture
        cap = _reactant_traced_forward_backward_capture_with_status(
            backend,
            params,
            input,
            target,
            loss_kind,
            rms_epsilon,
        )
        finite_ok, sub_ok = _reactant_apply_and_commit_train_step!(
            params,
            cap[4],
            moments,
            first_bp,
            second_bp,
            active_cohorts,
            codebooks,
            specs,
            hyper,
            cap[9],
            cap[10],
        )
        return (
            cap[1].output,
            cap[2],
            cap[3],
            cap[4],
            cap[1],
            cap[5],
            cap[6],
            cap[7],
            cap[8],
            finite_ok,
            sub_ok,
        )
    end
    inputs_ok =
        Kamerton.compute_all_finite(input, target) &
        Kamerton._compute_model_params_all_finite(params)
    fwd = Kamerton.compute_graph_forward(backend, params, input, rms_epsilon)
    loss, input_gradient, grad_params, bwd_finite_ok, subnormal_ok =
        Kamerton._compute_traced_loss_and_grad(
            backend,
            params,
            input,
            target,
            loss_kind,
            rms_epsilon,
        )
    finite_ok, sub_ok = _reactant_apply_and_commit_train_step!(
        params,
        grad_params,
        moments,
        first_bp,
        second_bp,
        active_cohorts,
        codebooks,
        specs,
        hyper,
        inputs_ok & Kamerton.compute_all_finite(fwd.output) & bwd_finite_ok,
        subnormal_ok,
    )
    return fwd.output, fill(loss), input_gradient, grad_params, finite_ok, sub_ok
end

function _reactant_invoke_train_step_kernel!(ctx, owner, entry, freeze, capture::Val)
    core = Kamerton
    model = owner.configuration.model_configuration
    opt_state = owner.optimizer_state
    active_d =
        core.backend_array(ctx.backend, core._compute_active_cohort_mask(model, freeze))
    step_fn = core.backend_compile_step(
        ctx.backend,
        _reactant_compute_train_step_kernel!;
        donate = true,
        sync = true,
    )
    return try
        core.backend_execution_scope(ctx.backend) do
            step_fn(
                ctx.backend,
                owner.params,
                opt_state.moments,
                opt_state.first_beta_products,
                opt_state.second_beta_products,
                entry.input,
                entry.target,
                active_d,
                opt_state.codebooks,
                owner.specs,
                owner.hyper,
                owner.loss_kind,
                owner.rms_epsilon,
                capture,
            )
        end
    catch
        owner.retired = true
        rethrow()
    end
end

function _reactant_require_train_step_status!(ctx, owner, finite_ok, subnormal_ok)
    if !Bool(Kamerton.backend_to_host(ctx.backend, finite_ok))
        owner.retired = true
        throw(
            Kamerton.OptimizerError(
                :nonfinite_update,
                "Reactant train-step produced nonfinite value",
            ),
        )
    end
    if !Bool(Kamerton.backend_to_host(ctx.backend, subnormal_ok))
        owner.retired = true
        throw(Kamerton.CapabilityRefused("reactant_subnormal_semantics_unavailable"))
    end
    return nothing
end

function _reactant_execute_train_step_kernel!(ctx, owner, entry, freeze)
    output_d, loss_d, ig_d, grads_d, finite_ok, subnormal_ok =
        _reactant_invoke_train_step_kernel!(ctx, owner, entry, freeze, Val(false))
    _reactant_verify_device_value(
        (output_d, loss_d, ig_d, grads_d),
        ctx.client,
        ctx.hardware_ordinal,
    )
    _reactant_require_train_step_status!(ctx, owner, finite_ok, subnormal_ok)
    return (; output_d, loss_d, ig_d, grads_d)
end

function _reactant_execute_train_step_capture_kernel!(ctx, owner, entry, freeze)
    res = _reactant_invoke_train_step_kernel!(ctx, owner, entry, freeze, Val(true))
    _reactant_verify_device_value(res[1:5], ctx.client, ctx.hardware_ordinal)
    _reactant_require_train_step_status!(ctx, owner, res[10], res[11])
    return (;
        output_d = res[1],
        loss_d = res[2],
        ig_d = res[3],
        grads_d = res[4],
        cache_d = res[5],
        output_gradient = res[6],
        gated_activation_gradients = res[7],
        layer_activation_gradients = res[8],
        per_sample_losses = res[9],
    )
end

function _reactant_train_step_capture_bytes(ctx, step, source_gen, groups, owned_runtime)
    core = Kamerton
    host_cache = core.compute_activation_cache_to_host(ctx.backend, step.cache_d)
    cache_records =
        core.compute_activation_cache_records(host_cache; include_aliases = false)
    anchor = (
        batch_identity = core._RUNNER_TRAIN_STEP_BATCH_IDENTITY,
        cache_integrity_digest = core.compute_activation_cache_digest(cache_records),
        parameter_generation_id = source_gen,
        capture_numeric_trace = false,
    )
    return _reactant_pack_compute_capture(ctx, groups, step, anchor, owned_runtime)
end

function _reactant_stage_train_step_owner(ctx, configuration, sources)
    core = Kamerton
    admitted, artifacts = sources.admitted, sources.artifacts
    owner = core.compute_load_training(
        ctx.backend,
        configuration,
        admitted.parameters,
        admitted.state;
        initialization = admitted.initialization,
        last_reset_event = admitted.history,
    )
    _reactant_verify_device_value(
        (owner.params, owner.optimizer_state),
        ctx.client,
        ctx.hardware_ordinal,
    )
    slot = core.compute_place_training_batch(owner, artifacts["input"], artifacts["target"])
    entry = owner._staged_batches[slot.slot_index]
    _reactant_verify_device_value(
        (entry.input, entry.target),
        ctx.client,
        ctx.hardware_ordinal,
    )
    opt_state = owner.optimizer_state
    id_pair = ((; input_sha256 = slot.input_sha256, target_sha256 = slot.target_sha256),)
    ledger_sha, event_sha = core._compute_validate_run_phase_sources(
        configuration,
        configuration.model_configuration,
        core._compute_require_training_optimizer_config(configuration),
        owner.initialization,
        opt_state.neuron_reset_generation_ledger,
        opt_state.last_reset_event,
        id_pair,
    )
    return (; owner, entry, id_pair, ledger_sha, event_sha)
end

function _reactant_compute_train_step_products(
    configuration::Kamerton.ConfigurationRecord,
    sources;
    capture_groups::Tuple = (),
)
    core = Kamerton
    ctx = _reactant_compute_observe_target(configuration)
    staged = _reactant_stage_train_step_owner(ctx, configuration, sources)
    owner, admitted = staged.owner, sources.admitted
    source_gen = owner.optimizer_state.parameter_generation_id.value
    step =
        isempty(capture_groups) ?
        _reactant_execute_train_step_kernel!(ctx, owner, staged.entry, admitted.freeze) :
        _reactant_execute_train_step_capture_kernel!(
            ctx,
            owner,
            staged.entry,
            admitted.freeze,
        )
    capture_bytes =
        isempty(capture_groups) ? nothing :
        _reactant_train_step_capture_bytes(
            ctx,
            step,
            source_gen,
            capture_groups,
            sources.owned_runtime,
        )
    core._compute_advance_host_lineage!(
        owner,
        admitted.freeze,
        staged.id_pair,
        staged.ledger_sha,
        staged.event_sha,
        1,
    )
    output = core._compute_cache_encode(
        "output",
        core.backend_to_host(ctx.backend, step.output_d),
    )
    records = core._compute_backward_records(
        configuration,
        core.backend_to_host(ctx.backend, step.ig_d),
        Float32(only(core.backend_to_host(ctx.backend, step.loss_d))),
        core.compute_parameters_to_host(ctx.backend, step.grads_d),
    )
    products = (;
        candidate = core.compute_train_dump_state(owner),
        output,
        records...,
        source_parameter_generation_id = source_gen,
        toolchain = _reactant_runtime_toolchain(
            ctx.observation,
            sources.owned_runtime.failure,
        ),
        observation = ctx.observation,
    )
    return capture_bytes === nothing ? products :
           merge(products, (; diagnostic_capture_bytes = capture_bytes))
end

"""Private numerical products only; ordinary registration and producer evidence remain caller-owned."""
function _reactant_runner_training_products(
    verb::String,
    configuration::Kamerton.ConfigurationRecord,
    sources,
)
    verb == "reset-neurons" &&
        return _reactant_runner_reset_candidate(configuration, sources)
    verb == "apply-optimizer" &&
        return _reactant_runner_apply_candidate(configuration, sources)
    verb in ("train-step", "train") || throw(
        sources.owned_runtime.failure(
            :operation_not_implemented,
            "Reactant resident training products require train-step or train",
        ),
    )
    admitted = sources.admitted
    if verb == "train-step"
        groups = sources.owned_runtime.capture_groups()
        return _reactant_compute_train_step_products(
            configuration,
            sources;
            capture_groups = groups,
        )
    end
    hasproperty(sources, :session_preparation) &&
        _runner_require_reactant_session_owner(configuration)
    ctx = _reactant_compute_observe_target(configuration)
    owner = Kamerton.compute_load_training(
        ctx.backend,
        configuration,
        admitted.parameters,
        admitted.state;
        initialization = admitted.initialization,
        last_reset_event = admitted.history,
    )
    _reactant_verify_device_value(
        (owner.params, owner.optimizer_state),
        ctx.client,
        ctx.hardware_ordinal,
    )
    if hasproperty(sources, :session_preparation)
        Kamerton.compute_prepare_training_step!(owner, admitted.freeze)
    end
    return sources.owned_training.products(owner)
end

function _reactant_runner_apply_candidate(configuration, sources)
    sources.owned_apply.prepare()
    ctx = _reactant_compute_observe_target(configuration)
    candidate = Kamerton._compute_apply_candidate(
        ctx.backend,
        configuration,
        sources.parameters,
        sources.gradients,
        sources.input_sha256,
        sources.target_sha256,
        sources.admitted.state,
        sources.admitted.initialization,
        sources.admitted.freeze;
        last_reset_event = sources.admitted.history,
    )
    return (; candidate, observation = ctx.observation)
end

function _reactant_runner_reset_candidate(configuration, sources)
    ctx = _reactant_compute_observe_target(configuration)
    result = Kamerton._compute_reset_candidate(
        ctx.backend,
        configuration,
        sources.admitted,
        sources.reset_request,
    )
    _reactant_verify_device_value(
        (result.resident_params, result.resident_state),
        ctx.client,
        ctx.hardware_ordinal,
    )
    return (; candidate = result.candidate, observation = ctx.observation)
end
