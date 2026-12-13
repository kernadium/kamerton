function _runner_capture_metadata_value!(metadata, metadata_rows, name)
    row = metadata_rows["metadata."*name]
    raw = _payload_bytes(row)
    row.dtype === UINT8 || throw(
        RunnerError(:invalid_capture_encoding, "diagnostic capture metadata dtype differs"),
    )
    if name == "capture_numeric_trace"
        row.shape == () && length(raw) == 1 && only(raw) in (0, 1) || throw(
            RunnerError(:invalid_capture_encoding, "diagnostic capture trace flag differs"),
        )
        metadata[name] = only(raw) == 1
    else
        row.shape == (UInt64(length(raw)),) &&
        !isempty(raw) &&
        all(byte -> 0x01 <= byte <= 0x7f, raw) || throw(
            RunnerError(
                :invalid_capture_encoding,
                "diagnostic capture metadata text differs",
            ),
        )
        metadata[name] = String(copy(raw))
    end
end

function _runner_capture_metadata_identity(configuration, metadata)
    _require_batch_identity(metadata["batch_identity"])
    all(
        name -> _is_sha256(metadata[name]),
        ("cache_integrity_digest", "parameter_generation_id"),
    ) &&
    metadata["protocol_contract_id"] == _RUNNER_PROTOCOL_CONTRACT_ID &&
    metadata["snapshot_type"] == "diagnostic_capture_v1" &&
    metadata["numeric_mode"] == String(configuration.execution_configuration.compute_dtype) ||
        throw(
            RunnerError(
                :invalid_capture_encoding,
                "diagnostic capture metadata identities differ",
            ),
        )
end

function _runner_capture_signal_groups(records)
    signals = Tuple(record for record in records if !startswith(record.name, "metadata."))
    groups = Tuple(
        group for group in _RUNNER_CAPTURE_GROUPS if any(signals) do record
            group == "gated_activation_gradients" ?
            endswith(record.name, ".gated_activation_gradient") :
            group == "layer_activation_gradients" ? startswith(record.name, "layers.") :
            group == "output_gradient" ? record.name == "output_gradient" :
            record.name == "per_sample_loss"
        end
    )
    isempty(groups) && throw(
        RunnerError(
            :invalid_capture_encoding,
            "diagnostic capture contains no selected group",
        ),
    )
    return signals, groups
end

# Inactive exact PROTOCOL-001 diagnostic-capture proposal preparation. This
# neither admits its schema nor activates an ordinary producer or namespace.
const _RUNNER_CAPTURE_GROUPS = (
    "gated_activation_gradients",
    "layer_activation_gradients",
    "output_gradient",
    "per_sample_losses",
)
const _RUNNER_CAPTURE_METADATA = (
    "batch_identity",
    "cache_integrity_digest",
    "capture_numeric_trace",
    "numeric_mode",
    "parameter_generation_id",
    "protocol_contract_id",
    "snapshot_type",
)

function _runner_capture_groups(sources)
    hasproperty(sources, :diagnostic_capture_groups) || return ()
    return _runner_capture_selection(
        _canonical_json(
            Dict("signal_groups" => collect(sources.diagnostic_capture_groups)),
        ),
    )
end

function _runner_capture_selection(bytes::AbstractVector{UInt8})
    document = _runner_closed_object(
        _parse_json(bytes),
        ("signal_groups",),
        "diagnostic capture selection",
    )
    _canonical_json(document) == bytes ||
        throw(ConfigurationError("diagnostic capture selection is not canonical"))
    groups = _runner_array(document["signal_groups"], "diagnostic capture signal groups")
    !isempty(groups) &&
    all(group -> group isa String && group in _RUNNER_CAPTURE_GROUPS, groups) &&
    allunique(groups) &&
    issorted(groups) || throw(
        ConfigurationError(
            "diagnostic capture selection differs from the closed ordered groups",
        ),
    )
    return Tuple(String(group) for group in groups)
end

function _runner_capture_plan(configuration, groups)
    model, workload =
        configuration.model_configuration, configuration.workload_configuration
    workload isa WorkloadConfiguration ||
        throw(ConfigurationError("diagnostic capture requires a workload"))
    storage = configuration.execution_configuration.compute_dtype === :bf16 ? BF16 : FP32
    rows = Tuple{String,TensorDType,Tuple}[]
    for group in groups
        if group == "gated_activation_gradients"
            append!(
                rows,
                (
                    (
                        _block_prefix(block) * "gated_activation_gradient",
                        storage,
                        (workload.batch_size, model.intermediate_width),
                    ) for block = 0:(Int(model.block_count)-1)
                ),
            )
        elseif group == "layer_activation_gradients"
            append!(
                rows,
                (
                    (
                        "layers." * lpad(string(layer), 8, '0') * ".activation_gradient",
                        storage,
                        (workload.batch_size, model.model_width),
                    ) for layer = 0:Int(model.block_count)
                ),
            )
        elseif group == "output_gradient"
            push!(
                rows,
                ("output_gradient", storage, (workload.batch_size, model.output_width)),
            )
        elseif group == "per_sample_losses"
            push!(rows, ("per_sample_loss", FP32, (workload.batch_size,)))
        else
            throw(ConfigurationError("diagnostic capture group is outside the proposal"))
        end
    end
    return Tuple(sort!(rows; by = first))
end

function _runner_capture_metadata_record(name, value)
    bytes = Vector{UInt8}(codeunits(value))
    !isempty(bytes) && all(byte -> 0x01 <= byte <= 0x7f, bytes) || throw(
        RunnerError(:invalid_capture_encoding, "diagnostic capture metadata text differs"),
    )
    return TensorRecord(
        name = "metadata." * name,
        dtype = UINT8,
        shape = (UInt64(length(bytes)),),
        payload = bytes,
    )
end

function _runner_capture_finite(record)
    all(isfinite, first(_tolerance_record_values(record))) ||
        throw(DiagnosticError(:invalid_snapshot, "diagnostic capture store must be finite"))
    return nothing
end

function _runner_capture_inventory(configuration, groups, records)
    by_name = Dict(record.name => record for record in records)
    plan = _runner_capture_plan(configuration, groups)
    length(by_name) == length(records) &&
    Set(keys(by_name)) == Set(first(row) for row in plan) || throw(
        RunnerError(
            :invalid_capture_encoding,
            "selected diagnostic capture inventory differs",
        ),
    )
    for (name, dtype, shape) in plan
        row = by_name[name]
        row.dtype === dtype && row.shape == shape || throw(
            RunnerError(
                :invalid_capture_encoding,
                "diagnostic capture store differs: " * name,
            ),
        )
    end
    return nothing
end

"""Pack already retained same-run stores; never compute or reconstruct a selected signal."""
function _runner_capture_pack(configuration, groups, records, anchor)
    _runner_capture_inventory(configuration, groups, records)
    foreach(_runner_capture_finite, records)
    _require_batch_identity(anchor.batch_identity)
    _is_sha256(anchor.cache_integrity_digest) &&
    _is_sha256(anchor.parameter_generation_id) || throw(
        RunnerError(:invalid_capture_encoding, "diagnostic capture anchor digests differ"),
    )
    anchor.capture_numeric_trace isa Bool || throw(
        RunnerError(
            :invalid_capture_encoding,
            "diagnostic capture trace flag is not boolean",
        ),
    )
    metadata = (
        _runner_capture_metadata_record("batch_identity", anchor.batch_identity),
        _runner_capture_metadata_record(
            "cache_integrity_digest",
            anchor.cache_integrity_digest,
        ),
        TensorRecord(
            name = "metadata.capture_numeric_trace",
            dtype = UINT8,
            shape = (),
            payload = UInt8[anchor.capture_numeric_trace ? 1 : 0],
        ),
        _runner_capture_metadata_record(
            "numeric_mode",
            String(configuration.execution_configuration.compute_dtype),
        ),
        _runner_capture_metadata_record(
            "parameter_generation_id",
            anchor.parameter_generation_id,
        ),
        _runner_capture_metadata_record(
            "protocol_contract_id",
            _RUNNER_PROTOCOL_CONTRACT_ID,
        ),
        _runner_capture_metadata_record("snapshot_type", "diagnostic_capture_v1"),
    )
    return write_tensor_pack((metadata..., records...))
end

function _runner_capture_decode(configuration, artifact)
    bytes = _runner_bytes(artifact.bytes)
    records = read_tensor_pack(
        bytes;
        expected_sha256 = artifact.reference.sha256,
        resource_budget = _runner_byte_length_tensorpack_budget(bytes, 64),
    )
    metadata_rows = Dict(
        record.name => record for record in records if startswith(record.name, "metadata.")
    )
    Set(keys(metadata_rows)) ==
    Set("metadata." * name for name in _RUNNER_CAPTURE_METADATA) || throw(
        RunnerError(
            :invalid_capture_encoding,
            "diagnostic capture metadata inventory differs",
        ),
    )
    metadata = Dict{String,Any}()
    for name in _RUNNER_CAPTURE_METADATA
        _runner_capture_metadata_value!(metadata, metadata_rows, name)
    end
    _runner_capture_metadata_identity(configuration, metadata)
    signals, groups = _runner_capture_signal_groups(records)
    # Only metadata and physical inventory are decoded here. Numerical values
    # are read after the consumer has joined the complete producer authority.
    _runner_capture_inventory(configuration, groups, signals)
    return (; metadata, groups, records = signals)
end
function _tolerance_record_values(record::TensorRecord)
    if record.dtype === FP32
        return Float64.(_float32_values(record.payload_storage)), nothing
    elseif record.dtype === BF16
        bytes = Vector{UInt8}(codeunits(record.payload_storage))
        codes = UInt16[_read_u16(bytes, index) for index = 1:2:length(bytes)]
        return Float64[Float64(reinterpret(Float32, UInt32(code) << 16)) for code in codes],
        codes
    end
    throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "comparison store dtype is unsupported",
        ),
    )
end
function _tolerance_graph_tensor_contracts(declarations, by_name, golden, candidate)
    problems = String[]
    for declaration in declarations
        name = declaration["comparison_id"]
        haskey(by_name, name) || throw(
            DiagnosticError(
                :invalid_tolerance_evidence,
                "observable is absent from tolerance asset",
            ),
        )
        row = by_name[name]
        dtype = row["numeric_mode"] == "bf16" ? BF16 : FP32
        for (role, records) in (("golden", golden), ("candidate", candidate))
            if !haskey(records, name)
                push!(problems, role * ":missing:" * name)
            elseif records[name].dtype !== dtype ||
                   records[name].shape != Tuple(UInt64.(row["shape"]))
                push!(problems, role * ":" * name * ":dtype_or_shape")
            end
        end
    end
    return problems
end
