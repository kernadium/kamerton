function Kamerton._runner_cached_backward_products(
    executor::Kamerton._RunnerForwardExecutor,
    request,
    configuration::ConfigurationRecord,
    sources,
)
    authority = Kamerton._cpu_cache_authority(executor, sources)
    Kamerton._runner_host_cache_state(
        executor,
        configuration,
        sources.parameters,
        authority.records,
        authority.metadata,
    )
    return Kamerton._cpu_backward_from_cache(configuration, sources, authority)
end
