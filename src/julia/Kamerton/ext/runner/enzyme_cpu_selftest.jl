function Kamerton._runner_selftest_graph_products(
    ::Kamerton._RunnerForwardExecutor,
    context,
    row,
    execution::ExecutionConfiguration,
)
    (; source, configuration, inputs) =
        Kamerton._runner_selftest_graph_fixture(context, row, execution)
    sources = Kamerton._runner_forward_sources(configuration, inputs)
    ops = Kamerton._compute_prepare_graph_operands(
        configuration,
        sources.parameters,
        sources.input,
        sources.target,
    )
    backend = Kamerton.cpu_blas_backend()
    fwd = Kamerton.compute_graph_forward_with_cache(
        backend,
        ops.host_params,
        ops.input_host,
        ops.rms_epsilon,
    )
    bwd = Kamerton.compute_graph_backward_from_cache(
        backend,
        ops.host_params,
        fwd.cache,
        ops.target_host::AbstractMatrix,
        ops.loss_kind::Val,
    )
    forward_records = TensorRecord[
        Kamerton._compute_cache_encode(
            Kamerton._block_prefix(index - 1) * "next_residual_stream",
            block.next_residual_stream,
        ) for (index, block) in enumerate(fwd.cache.blocks)
    ]
    push!(forward_records, Kamerton._compute_cache_encode("output_projection", fwd.output))
    backward_records = Kamerton._runner_selftest_backward_records(
        Kamerton._compute_backward_records(
            configuration,
            bwd.input_gradient,
            Float32(bwd.loss),
            bwd.param_gradients,
        ),
    )
    return (;
        configuration,
        source,
        forward_records = Tuple(forward_records),
        backward_records,
    )
end
