function _cpu_training_owner(configuration::ConfigurationRecord, admitted)
    return compute_load_training(
        cpu_blas_backend(),
        configuration,
        admitted.parameters,
        admitted.state;
        initialization = admitted.initialization,
        last_reset_event = admitted.history,
    )
end

function _cpu_prepare_training_session(request, configuration, sources)
    owner = _cpu_training_owner(configuration, sources.admitted)
    compute_prepare_training_step!(owner, sources.admitted.freeze)
    return _runner_prepare_resident_training_session(request, sources, owner)
end

function _cpu_run_training_steps(request, configuration, artifacts, admitted, ordinals)
    owner = _cpu_training_owner(configuration, admitted)
    products = _runner_resident_training_products(
        request,
        (; artifacts, admitted, ordinals),
        owner,
    )
    return products.candidate, products.steps
end
