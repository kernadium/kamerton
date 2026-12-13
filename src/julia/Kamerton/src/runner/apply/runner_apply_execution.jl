


function _runner_native_apply_execution_candidate(
    executor::AbstractRunnerExecutor,
    request,
    configuration,
    authority,
    admitted,
    gradients,
)
    sources = (;
        parameters = authority.parameters,
        gradients,
        admitted,
        input_sha256 = authority.input_sha256,
        target_sha256 = authority.target_sha256,
    )
    return _runner_native_training_products(
        executor,
        request,
        configuration,
        _runner_owned_apply_sources(configuration, sources),
    )
end

function _runner_execute_apply_optimizer(
    executor::AbstractRunnerExecutor,
    request::RunnerRequest,
    inputs::Tuple,
)
    try
        configuration = _runner_admit_apply_optimizer(
            executor,
            request,
            _runner_apply_configuration(request),
        )
        artifacts = Dict(
            artifact.reference.name => artifact for
            artifact in _authenticate_dispatch_inputs(request, inputs)
        )
        # Every join completes before numerical work (PROTOCOL-001 state_lineage_inputs).
        authority = _runner_gradient_authority(
            request,
            configuration,
            artifacts,
            _runner_consumed_versions(),
        )
        admitted = _runner_apply_state(configuration, artifacts, authority.parameters)
        gradients = _runner_imported_gradients(
            configuration.model_configuration,
            authority.parameters,
            artifacts["gradient_snapshot"],
        )
        candidate = _runner_apply_execution_candidate(
            executor,
            request,
            configuration,
            authority,
            admitted,
            gradients,
        )
        outputs, evidence = _runner_apply_products(
            request,
            configuration,
            artifacts,
            authority.parameters,
            admitted,
            candidate,
        )
        return _runner_apply_result(
            request,
            outputs,
            evidence,
            admitted.descriptor.configuration_sha,
        )
    catch error
        return _runner_apply_failure(request, error)
    end
end
