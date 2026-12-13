function _runner_host_train_step_products end

function _runner_train_step_execution_products(
    ::_RunnerForwardExecutor,
    request,
    configuration,
    artifacts,
    admitted,
    facts,
)
    producer = _runner_producer_identity(
        _RUNNER_BACKWARD_FAMILY_ID,
        :host,
        facts.source,
        facts.locks,
        (),
    )
    return _runner_host_train_step_products(
        request,
        configuration,
        artifacts,
        admitted,
        (; producer, versions = facts.versions),
    )
end

function _cpu_train_step_gradients(
    configuration::ConfigurationRecord,
    parameters::ParameterRegistry,
    grad_bytes::Vector{UInt8},
)
    grad_payload = RunnerArtifactPayload(
        RunnerOutputDeclaration(
            "gradient_snapshot",
            _RUNNER_TENSORPACK_IDENTITY...,
            "gradient_snapshot.tensorpack",
        ),
        grad_bytes,
    )
    return _runner_imported_gradients(
        configuration.model_configuration,
        parameters,
        grad_payload,
    )
end

function _cpu_train_step_products(
    request::RunnerRequest,
    configuration::ConfigurationRecord,
    artifacts::Dict,
    admitted,
    provenance,
)
    phase_sources =
        _runner_native_phase_sources(configuration, artifacts["input"], artifacts["target"])
    decoded = phase_sources.source_tensor()
    ops = _compute_prepare_graph_operands(
        configuration,
        admitted.parameters,
        decoded.input,
        decoded.target,
    )
    backend = cpu_blas_backend()
    fwd = compute_graph_forward_with_cache(
        backend,
        ops.host_params,
        ops.input_host,
        ops.rms_epsilon,
    )
    compute_all_finite(fwd.output) || throw(
        DataTypeError(
            :nonfinite_forward_output,
            "train-step forward produced a non-finite output",
        ),
    )
    target_host = ops.target_host::AbstractMatrix
    loss_kind = ops.loss_kind::Val
    bwd = compute_graph_backward_from_cache(
        backend,
        ops.host_params,
        fwd.cache,
        target_host,
        loss_kind,
    )
    records = _compute_backward_records(
        configuration,
        bwd.input_gradient,
        Float32(bwd.loss),
        bwd.param_gradients,
    )
    grad_bytes = write_tensor_pack(records.gradient_records)
    gradients = _cpu_train_step_gradients(configuration, admitted.parameters, grad_bytes)
    candidate = _compute_apply_candidate(
        backend,
        configuration,
        admitted.parameters,
        gradients,
        decoded.input_sha256,
        decoded.target_sha256,
        admitted.state,
        admitted.initialization,
        admitted.freeze;
        last_reset_event = admitted.history,
    )
    return _runner_pack_train_step(
        request,
        configuration,
        artifacts,
        admitted,
        candidate,
        _runner_forward_tensorpack("output", fwd.output),
        write_tensor_pack(records.backward_records),
        grad_bytes,
        provenance,
    )
end
