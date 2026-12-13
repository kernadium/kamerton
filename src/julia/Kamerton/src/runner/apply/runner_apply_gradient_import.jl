"""The complete FP32 gradient registry of the consumed snapshot, with exact parameter-key and shape parity."""
function _runner_imported_gradients(
    model::ModelConfiguration,
    parameters::ParameterRegistry,
    artifact::RunnerArtifactPayload,
)
    bytes = _runner_bytes(artifact.bytes)
    records = read_tensor_pack(
        bytes;
        expected_sha256 = artifact.reference.sha256,
        resource_budget = _engine_state_resource_budget(plan_parameter_shapes(model)),
    )
    by_name = Dict(record.name => record for record in records)
    length(by_name) == length(records) == length(parameters) || throw(
        _runner_producer_mismatch(
            "gradient snapshot inventory differs from the parameter plan",
        ),
    )
    views = Dict{String,TensorView}()
    for entry in parameters
        name = entry.descriptor.name.canonical_name
        record = get(by_name, name, nothing)
        shape = entry.descriptor.shape.dimensions
        record !== nothing && record.dtype === FP32 && record.shape == shape || throw(
            _runner_producer_mismatch(
                "gradient snapshot record $name differs from the parameter plan",
            ),
        )
        values = _float32_values(record.payload_storage)
        views[name] = _runner_canonical_tensor_view(values, shape, FP32)
    end
    return GradientRegistry(parameters, views, Val(:owned))
end
