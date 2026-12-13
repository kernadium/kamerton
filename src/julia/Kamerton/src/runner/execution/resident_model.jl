# In-process entry points bind an admitted route to its prediction or training implementation.
"""Select the declared CPU BLAS route or verify the requested PJRT device before loading."""
function _julia_resident_backend(configuration::ConfigurationRecord)
    execution = configuration.execution_configuration
    _julia_matching_execution_declaration(execution, (:host,)) !== nothing &&
        return cpu_blas_backend()
    _julia_reactant_backend_id(execution) === nothing &&
        throw(CapabilityRefused("resident_execution_route_not_implemented"))
    extension = Base.get_extension(@__MODULE__, :KamertonReactantExt)
    extension === nothing && throw(CapabilityRefused("reactant_runtime_not_loaded"))
    extension._require_reactant_model_storage(configuration)
    return extension._reactant_compute_observe_target(configuration).backend
end

function _load_prediction(::Val{:julia}, configuration, parameters)
    return compute_load_prediction(
        _julia_resident_backend(configuration),
        configuration,
        parameters,
    )
end

function _load_training(
    ::Val{:julia},
    configuration,
    parameters,
    state,
    initialization;
    last_reset_event,
)
    return _compute_load_training_on(
        _julia_resident_backend,
        configuration,
        parameters,
        state;
        initialization,
        last_reset_event,
    )
end

"""Train on one authenticated pair and return the completed update count and scalar loss."""
function train_step!(
    owner::ComputeTrainOwner,
    input::TensorView,
    target::TensorView,
    freeze::OptimizerFreezeSelection;
    input_sha256 = nothing,
    target_sha256 = nothing,
)
    compute_train_step!(owner, input, target, freeze; input_sha256, target_sha256)
    return (;
        update_count = owner.optimizer_state.update_count,
        loss = compute_train_read_last_loss(owner),
    )
end

"""Predict with the training owner's current weights without advancing its optimizer."""
function predict!(owner::ComputeTrainOwner, input::TensorView, target::TensorView)
    _compute_require_active_owner(owner)
    staged = _compute_prepare_staged_batch_arrays(
        owner.configuration,
        input,
        target,
        nothing,
        nothing,
    )
    backend = owner.backend
    placed_input = backend_array(backend, staged.input_host)
    placed_target = backend_array(backend, staged.target_host)
    output, loss, finite_ok, subnormal_ok = backend_execution_scope(backend) do
        prediction = backend_compile_step(backend, _compute_forward_loss_kernel)
        prediction(
            backend,
            owner.params,
            placed_input,
            placed_target,
            owner.loss_kind,
            owner.rms_epsilon,
        )
    end
    _require_compute_status(backend, finite_ok, subnormal_ok)
    return (; output, loss = Float32(only(backend_to_host(backend, loss))))
end
