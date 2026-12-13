function _cpu_build_host_cache_state(
    configuration::ConfigurationRecord,
    parameters::ParameterRegistry,
    records,
    batch_identity::String,
)
    workload = configuration.workload_configuration::WorkloadConfiguration
    views = _runner_cache_tensor_views(configuration, records)
    blocks = ntuple(Int(configuration.model_configuration.block_count)) do index
        prefix = _block_prefix(index - 1)
        _BlockActivationRecord(;
            block_number = index - 1,
            residual_stream = views[prefix*"residual_stream"],
            normalization_scale = views[prefix*"normalization_scale"],
            mean_square = views[prefix*"mean_square"],
            inverse_root_mean_square = views[prefix*"inverse_root_mean_square"],
            normalized = views[prefix*"normalized"],
            up_projection = views[prefix*"up_projection"],
            gate_projection = views[prefix*"gate_projection"],
            gated_activation = views[prefix*"gated_activation"],
            next_residual_stream = views[prefix*"next_residual_stream"],
        )
    end
    final = _FinalNormalizationRecord(;
        residual_stream = views["final_normalization.residual_stream"],
        normalization_scale = views["final_normalization.normalization_scale"],
        mean_square = views["final_normalization.mean_square"],
        inverse_root_mean_square = views["final_normalization.inverse_root_mean_square"],
        normalized = views["final_normalization.normalized"],
    )
    staged = _ForwardState(;
        parameter_generation_id = parameters.parameter_generation_id,
        batch_identity,
        execution_profile = _native_phase_profile(configuration),
        workload_configuration = workload,
        compute_input = views["input"],
        input_projection = views["input_projection"],
        blocks,
        final_normalization = final,
        output = views["output"],
        integrity_digest = "",
        authority = _ForwardAuthority(true),
    )
    digest = _forward_state_integrity_digest(configuration.model_configuration, staged)
    return (; workload, views, blocks, final, digest)
end

"""Authenticate retained host stores without computing or publishing a forward result."""
function _runner_host_cache_state(
    ::_RunnerForwardExecutor,
    configuration,
    parameters,
    records,
    metadata,
)
    _runner_require_host_execution(configuration.execution_configuration)
    built = _cpu_build_host_cache_state(
        configuration,
        parameters,
        records,
        metadata["batch_identity"],
    )
    built.digest == metadata["integrity_digest"] || throw(
        _runner_producer_mismatch(
            "restored cache integrity does not match its retained native metadata",
        ),
    )
    return (; built.workload, built.views, built.blocks, built.final)
end

_runner_cache_forward_failure(executor::_RunnerForwardExecutor, request, error) =
    _runner_forward_failure(request, error)

_runner_cache_consumer_failure(
    executor::_RunnerForwardExecutor,
    request,
    error,
    operation,
) = _runner_operation_failure(request, error, operation)
function _runner_cached_forward_products(
    ::_RunnerForwardExecutor,
    request,
    configuration,
    sources,
)
    ops = _compute_prepare_graph_operands(
        configuration,
        sources.parameters,
        sources.input,
        sources.target,
    )
    fwd = compute_graph_forward_with_cache(
        cpu_blas_backend(),
        ops.host_params,
        ops.input_host,
        ops.rms_epsilon,
    )
    _require_activation_cache_finite(fwd.cache)
    target_host = ops.target_host
    loss_kind = ops.loss_kind
    loss =
        target_host === nothing || loss_kind === nothing ? nothing :
        Float32(_compute_loss_from_output(fwd.output, target_host, loss_kind))
    loss === nothing ||
        isfinite(loss) ||
        throw(
            DataTypeError(
                :nonfinite_forward_output,
                "cached forward produced a non-finite loss",
            ),
        )
    records = compute_activation_cache_records(
        fwd.cache;
        params = ops.host_params,
        include_aliases = true,
    )
    batch_identity = "ordinary_forward"
    digest = _cpu_build_host_cache_state(
        configuration,
        sources.parameters,
        records,
        batch_identity,
    ).digest
    metadata = _runner_cache_metadata(
        configuration,
        sources.parameters,
        batch_identity,
        digest,
        "kamerton.julia_host_cache/v1",
    )
    return (;
        output = _compute_cache_encode("output", fwd.output),
        loss = loss === nothing ? nothing : _compute_scalar_loss_record(loss),
        records,
        metadata,
        toolchain = (),
    )
end

function _cpu_cache_authority(executor, sources)
    authority = sources.cache
    authority.metadata["schema"] == "kamerton.julia_host_cache/v1" ||
        throw(RunnerError(:invalid_cache_encoding, "cache belongs to another native codec"))
    _runner_require_cache_producer_match(
        authority,
        _runner_cache_producer(executor, ()),
        "native cache requires its exact original producer/build",
    )
    return authority
end
