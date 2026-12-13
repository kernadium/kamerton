"""The ordinary command uses the unified loaded-model prediction owner."""
function _reactant_runner_forward_sequence(configuration, sources)
    ctx = _reactant_compute_observe_target(configuration)
    owner = Kamerton.compute_load_prediction(ctx.backend, configuration, sources.parameters)
    _reactant_verify_device_value(owner.params, ctx.client, ctx.hardware_ordinal)
    result =
        Kamerton._runner_predict_sequence!(owner, sources.inputs, sources.forward_count)
    _reactant_verify_device_value(result, ctx.client, ctx.hardware_ordinal)
    return (_reactant_runner_sequence_record(configuration, result),)
end

function _reactant_runner_sequence_record(configuration, result)
    model, workload =
        configuration.model_configuration, configuration.workload_configuration
    return _reactant_graph_diagnostic_record(
        "output",
        result,
        (workload.batch_size, model.output_width),
    )
end

"""Keep one unified traced prediction owner and its compiled executable alive across RUNs."""
function _reactant_prepare_forward_session(request, configuration, sources)
    ctx = _reactant_compute_observe_target(configuration)
    owner = Kamerton.compute_load_prediction(ctx.backend, configuration, sources.parameters)
    _reactant_verify_device_value(owner.params, ctx.client, ctx.hardware_ordinal)
    return Kamerton._runner_loaded_forward_session(
        Reactant.ConcreteRArray,
        request,
        sources,
        owner,
        output -> _reactant_runner_sequence_record(configuration, output);
        run_scope = operation -> Kamerton.backend_execution_scope(operation, ctx.backend),
    )
end
