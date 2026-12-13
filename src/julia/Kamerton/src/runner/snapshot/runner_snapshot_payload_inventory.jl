_runner_content_identity(reference::RunnerArtifactReference) = Dict{String,Any}(
    "name" => reference.name,
    "contract_id" => reference.contract_id,
    "media_type" => reference.media_type,
    "byte_count" => string(reference.byte_count),
    "sha256" => reference.sha256,
)

"""RFC 8785 projection of the five-field GRAPH-001 descriptors in generation order."""
function _runner_parameter_inventory_sha256(model::ModelConfiguration)
    rows = Any[
        Dict{String,Any}(
            "name" => descriptor.name.canonical_name,
            "shape" =>
                Any[string(dimension) for dimension in descriptor.shape.dimensions],
            "kind" => String(descriptor.kind),
            "graph_role" => String(descriptor.graph_role),
            "block_ordinal" =>
                descriptor.block_ordinal === nothing ? nothing :
                string(descriptor.block_ordinal),
        ) for descriptor in plan_parameter_shapes(model)
    ]
    return bytes2hex(sha256(_canonical_json(rows)))
end

_runner_byte_length_tensorpack_budget(bytes, divisor::Int = _TENSORPACK_HEADER_BYTE_COUNT) =
    TensorPackResourceBudget(
        maximum_file_byte_count = length(bytes),
        maximum_tensor_count = div(length(bytes), divisor),
        maximum_total_payload_byte_count = length(bytes),
    )

"""Strictly re-read the produced gradient pack and project its physical record inventory."""
function _runner_payload_inventory(
    artifact::RunnerArtifactPayload;
    activation_cache::Bool = false,
)
    bytes = _runner_bytes(artifact.bytes)
    budget = _runner_byte_length_tensorpack_budget(bytes)
    _, metadata = _runner_snapshot_fact("produced gradient snapshot") do
        _authenticate_tensorpack(
            bytes;
            expected_sha256 = artifact.reference.sha256,
            resource_budget = budget,
        )
    end
    records = Any[]
    for entry in metadata
        activation_cache ||
            entry.dtype === FP32 ||
            throw(_runner_snapshot_error("gradient snapshot must contain FP32 gradients"))
        push!(
            records,
            Dict{String,Any}(
                "name" => entry.name,
                "dtype_code" => Int(_tensorpack_dtype_code(entry.dtype)),
                "shape_dimensions" => Any[string(dimension) for dimension in entry.shape],
                # Julia ranges are one-based; the protocol offset is the zero-based absolute byte.
                "payload_offset_bytes" => string(first(entry.payload_range) - 1),
                "payload_byte_count" => string(length(entry.payload_range)),
            ),
        )
    end
    return Dict{String,Any}(
        "artifact" => _runner_content_identity(artifact.reference),
        "records" => records,
        "records_sha256" => bytes2hex(sha256(_canonical_json(records))),
    )
end
