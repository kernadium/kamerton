function _cpu_backward_from_cache(configuration, sources, authority)
    host = _runner_prepare_cached_backward_host(
        configuration,
        sources,
        authority;
        include_aliases = true,
    )
    bwd = try
        compute_graph_backward_from_cache(
            cpu_blas_backend(),
            host.host_params,
            host.host_cache,
            host.target_host,
            host.loss_kind,
        )
    finally
        sources.cache_authority_consumed[] = true
    end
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
