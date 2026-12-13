function _cpu_blas_forward_record(name::String, value, _shape)
    return name == "loss" ? _compute_scalar_loss_record(Float32(value)) :
           _compute_cache_encode(name, value)
end

function _cpu_blas_forward_values(
    backend::CpuBlasBackend,
    configuration::ConfigurationRecord,
    sources,
)
    workload = configuration.workload_configuration::WorkloadConfiguration
    if sources.target === nothing &&
       workload.loss_identity === nothing &&
       configuration.optimizer_configuration === nothing
        owner = compute_load_prediction(backend, configuration, sources.parameters)
        return (; output = compute_predict!(owner, sources.input), loss = nothing)
    end
    ops = _compute_prepare_graph_operands(
        configuration,
        sources.parameters,
        sources.input,
        sources.target,
    )
    fwd = compute_graph_forward(backend, ops.host_params, ops.input_host, ops.rms_epsilon)
    compute_all_finite(fwd.output) || throw(
        DataTypeError(:nonfinite_forward_output, "forward produced a non-finite output"),
    )
    target_host = ops.target_host
    loss_kind = ops.loss_kind
    loss =
        target_host === nothing || loss_kind === nothing ? nothing :
        Float32(_compute_loss_from_output(fwd.output, target_host, loss_kind))
    loss === nothing ||
        isfinite(loss) ||
        throw(
            DataTypeError(:nonfinite_forward_output, "forward produced a non-finite loss"),
        )
    return (; output = fwd.output, loss)
end
