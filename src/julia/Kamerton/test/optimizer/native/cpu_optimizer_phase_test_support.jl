"""Capture gradients from the shipping OpenBLAS backward before lending them to an optimizer."""
function cpu_phase_backward(configuration, parameters, input, target)
    decoded =
        Kamerton._runner_native_phase_sources(configuration, input, target).source_tensor()
    products = Kamerton._cpu_backward_products(
        configuration,
        (; parameters, input = decoded.input, target = decoded.target),
    )
    bytes = write_tensor_pack(products.gradient_records)
    gradients = Kamerton._cpu_train_step_gradients(configuration, parameters, bytes)
    return (;
        configuration,
        parameters,
        input,
        target,
        gradients,
        gradient_sha256 = bytes2hex(sha256(bytes)),
    )
end

function cpu_phase_request(phase, state, initialization, freeze; last_reset_event = nothing)
    return Kamerton._native_optimizer_request(
        phase.configuration,
        phase.parameters,
        phase.gradients,
        phase.gradient_sha256,
        phase.input.reference.sha256,
        phase.target.reference.sha256,
        state,
        initialization,
        freeze;
        last_reset_event,
    )
end

"""Consume the original captured digest, so substitutions after backward remain detectable."""
function cpu_phase_apply(phase, state, initialization, freeze; last_reset_event = nothing)
    request = cpu_phase_request(phase, state, initialization, freeze; last_reset_event)
    updated = Kamerton.compute_apply_optimizer_step(
        Kamerton.cpu_blas_backend(),
        phase.configuration.model_configuration,
        phase.configuration.optimizer_configuration,
        request,
    )
    return (;
        parameter_registry = updated.parameter_registry,
        state_and_ledger = OptimizerStateAndLedger(
            updated.optimizer_state,
            state.neuron_reset_generation_ledger,
        ),
    )
end

"""Exercise the independent resident training API, including its real load, step and dump."""
function cpu_resident_update(
    configuration,
    parameters,
    state,
    initialization,
    input,
    target,
    freeze;
    last_reset_event = nothing,
)
    owner = Kamerton.compute_load_training(
        Kamerton.cpu_blas_backend(),
        configuration,
        parameters,
        state;
        initialization,
        last_reset_event,
    )
    slot = Kamerton.compute_place_training_batch(owner, input, target)
    Kamerton.compute_train_step!(owner, slot, freeze)
    return Kamerton.compute_train_dump_state(owner)
end
