_runner_backward_numerics_failure(::_RunnerForwardExecutor, request::RunnerRequest, error) =
    _runner_operation_failure(request, error, "backward")

function _cpu_backward_products(configuration::ConfigurationRecord, sources)
    ops = _compute_prepare_graph_operands(
        configuration,
        sources.parameters,
        sources.input,
        sources.target,
    )
    bwd = _compute_require_finite_backward(
        compute_graph_backward(
            cpu_blas_backend(),
            ops.host_params,
            ops.input_host,
            ops.target_host::AbstractMatrix,
            ops.loss_kind::Val,
            ops.rms_epsilon,
        ),
        "CPU BLAS backward produced a non-finite loss or gradient",
    )
    records = _compute_backward_records(
        configuration,
        bwd.input_gradient,
        Float32(bwd.loss),
        bwd.param_gradients,
    )
    return (;
        records...,
        source_parameter_generation_id = sources.parameters.parameter_generation_id.value,
        toolchain = (),
    )
end
