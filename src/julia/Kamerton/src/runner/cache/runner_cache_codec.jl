const _RUNNER_CACHE_BLOCK_INTERMEDIATES = (
    "mean_square",
    "inverse_root_mean_square",
    "normalized",
    "up_projection",
    "gate_projection",
    "gated_activation",
    "next_residual_stream",
)

"""Resident formats retain independent activations, not aliases of supplied parameter mirrors."""
function _runner_device_cache_plan(configuration)
    return filter(_runner_graph_cache_plan(configuration)) do row
        !endswith(row[1], ".residual_stream") && !endswith(row[1], ".normalization_scale")
    end
end

function _runner_rms_norm_cache_rows(
    prefix::String,
    dtype::TensorDType,
    batch::UInt64,
    model_width::UInt64,
)
    return (
        (prefix * "residual_stream", dtype, (batch, model_width)),
        (prefix * "normalization_scale", dtype, (model_width,)),
        (prefix * "mean_square", FP32, (batch,)),
        (prefix * "inverse_root_mean_square", FP32, (batch,)),
        (prefix * "normalized", dtype, (batch, model_width)),
    )
end

"""Host-native retained inventory. These are existing stores, never recomputed activations."""
function _runner_graph_cache_plan(configuration::ConfigurationRecord)
    model, workload =
        configuration.model_configuration, configuration.workload_configuration
    batch = workload.batch_size
    dtype = configuration.execution_configuration.storage_dtype === :bf16 ? BF16 : FP32
    rows = Tuple{String,TensorDType,Tuple}[
        ("input", dtype, (batch, model.input_width)),
        ("input_projection", dtype, (batch, model.model_width)),
    ]
    for block = 0:(Int(model.block_count)-1)
        prefix = _block_prefix(block)
        append!(rows, _runner_rms_norm_cache_rows(prefix, dtype, batch, model.model_width))
        for (name, kind, shape) in (
            ("up_projection", dtype, (batch, model.intermediate_width)),
            ("gate_projection", dtype, (batch, model.intermediate_width)),
            ("gated_activation", dtype, (batch, model.intermediate_width)),
            ("next_residual_stream", dtype, (batch, model.model_width)),
        )
            push!(rows, (prefix * name, kind, shape))
        end
    end
    append!(
        rows,
        _runner_rms_norm_cache_rows(
            "final_normalization.",
            dtype,
            batch,
            model.model_width,
        ),
    )
    push!(rows, ("output", dtype, (batch, model.output_width)))
    return Tuple(rows)
end

function _runner_host_cache_records(state::_ForwardState)
    rows = TensorRecord[
        _runner_tensor_record("input", state.compute_input),
        _runner_tensor_record("input_projection", state.input_projection),
    ]
    for block in state.blocks
        for name in fieldnames(typeof(block))[2:end]
            push!(
                rows,
                _runner_tensor_record(
                    _block_prefix(block.block_number) * String(name),
                    getfield(block, name)::TensorView,
                ),
            )
        end
    end
    for name in fieldnames(typeof(state.final_normalization))
        push!(
            rows,
            _runner_tensor_record(
                "final_normalization." * String(name),
                getfield(state.final_normalization, name),
            ),
        )
    end
    push!(rows, _runner_tensor_record("output", state.output))
    return Tuple(rows)
end

"""Decode exact stores and shapes before minting any native one-use authority."""
function _runner_cache_tensor_views(
    configuration,
    records;
    expected = _runner_graph_cache_plan(configuration),
)
    rows = Dict(row.name => row for row in records)
    Set(keys(rows)) == Set(first(row) for row in expected) &&
    length(rows) == length(records) || throw(
        RunnerError(
            :invalid_cache_encoding,
            "native cache inventory is incomplete or contains extra records",
        ),
    )
    views = Dict{String,TensorView}()
    for (name, dtype, shape) in expected
        row = rows[name]
        row.dtype === dtype && row.shape == shape || throw(
            RunnerError(
                :invalid_cache_encoding,
                "native cache store dtype or shape differs for $name",
            ),
        )
        bytes = _payload_bytes(row)
        values =
            dtype === FP32 ? _float32_values(row.payload_storage) :
            BFloat16[BFloat16(_read_u16(bytes, index)) for index = 1:2:length(bytes)]
        foreach(_require_finite, values)
        views[name] = _runner_canonical_tensor_view(values, shape, dtype)
    end
    return views
end

function _runner_retained_device_cache_records(
    plan,
    allocations::Dict{String,Any},
    block_allocations,
    record_builder,
)
    for (index, pairs) in enumerate(block_allocations)
        prefix = _block_prefix(index - 1)
        for (name, allocation) in pairs
            allocations[prefix*name] = allocation
        end
    end
    return Tuple(
        record_builder(name, allocations[name], shape) for (name, _, shape) in plan
    )
end

function _runner_retained_device_cache_products(
    parameters,
    records,
    owned_runtime;
    schema::String,
    loss = nothing,
    toolchain = (),
)
    digest = bytes2hex(sha256(write_tensor_pack(records)))
    metadata = owned_runtime.cache_metadata(parameters, "ordinary_forward", digest, schema)
    output = only(record for record in records if record.name == "output")
    return (; output, loss, records, metadata, toolchain)
end

function _runner_require_cache_producer_match(
    authority,
    expected_producer,
    message::String;
    mismatch = _runner_producer_mismatch,
)
    _canonical_json(authority.producer) == _canonical_json(expected_producer) ||
        throw(mismatch(message))
    return nothing
end

function _runner_restore_device_cache_views(
    authority,
    owned_runtime;
    schema::String,
    digest_message::String,
)
    authority.metadata["schema"] == schema || throw(
        owned_runtime.failure(
            :invalid_cache_encoding,
            "cache belongs to another native codec",
        ),
    )
    bytes2hex(sha256(write_tensor_pack(authority.records))) ==
    authority.metadata["integrity_digest"] ||
        throw(owned_runtime.producer_mismatch(digest_message))
    return owned_runtime.cache_views(authority.records, owned_runtime.cache_plan())
end

function _runner_upload_device_cache_views(views, upload, verify_device)
    arrays = Dict(name => upload(view) for (name, view) in views)
    foreach(verify_device, values(arrays))
    return arrays
end

_runner_cached_backward_anchor(
    authority,
    parameters;
    batch_identity::String = authority.metadata["batch_identity"],
    capture_numeric_trace::Bool = false,
) = (;
    batch_identity,
    cache_integrity_digest = authority.metadata["integrity_digest"],
    parameter_generation_id = parameters.parameter_generation_id.value,
    capture_numeric_trace,
)
