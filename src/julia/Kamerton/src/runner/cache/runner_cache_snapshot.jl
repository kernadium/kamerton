const _RUNNER_CACHE_METADATA_FIELDS = (
    "schema",
    "configuration",
    "parameter_generation_id",
    "parameter_fingerprint_sha256",
    "batch_identity",
    "integrity_digest",
)

function _runner_cache_metadata(configuration, parameters, batch, integrity, schema)
    return Dict{String,Any}(
        "schema" => schema,
        "configuration" => _parse_json(serialize_configuration(configuration)),
        "parameter_generation_id" => parameters.parameter_generation_id.value,
        "parameter_fingerprint_sha256" =>
            _parameter_generation_id(parameters.entries).value,
        "batch_identity" => batch,
        "integrity_digest" => integrity,
    )
end

function _runner_cache_pack(records, metadata)
    bytes = _canonical_json(metadata)
    record = TensorRecord(
        name = "metadata",
        dtype = UINT8,
        shape = (UInt64(length(bytes)),),
        payload = bytes,
    )
    return write_tensor_pack((records..., record))
end

function _runner_cache_decode(artifact::RunnerArtifactPayload)
    bytes = _runner_bytes(artifact.bytes)
    records = read_tensor_pack(
        bytes;
        expected_sha256 = artifact.reference.sha256,
        resource_budget = _runner_byte_length_tensorpack_budget(bytes),
    )
    metadata_rows = filter(row -> row.name == "metadata", records)
    length(metadata_rows) == 1 ||
        throw(RunnerError(:invalid_cache_encoding, "cache metadata is missing"))
    row = only(metadata_rows)
    row.dtype === UINT8 && row.shape == (UInt64(length(_payload_bytes(row))),) || throw(
        RunnerError(:invalid_cache_encoding, "cache metadata has an invalid storage shape"),
    )
    metadata = _runner_decode_cache_metadata(row)
    configuration = try
        metadata["batch_identity"] isa String ||
            throw(ConfigurationError("cache batch identity is not a string"))
        _require_batch_identity(metadata["batch_identity"])
        configuration_bytes = _canonical_json(metadata["configuration"])
        validate_configuration(
            parse_configuration(
                configuration_bytes;
                expected_byte_count = length(configuration_bytes),
                expected_sha256 = bytes2hex(sha256(configuration_bytes)),
            ),
        )
    catch error
        error isa Union{ConfigurationError,EngineError} || rethrow()
        throw(RunnerError(:invalid_cache_encoding, sprint(showerror, error)))
    end
    configuration.workload_configuration isa WorkloadConfiguration ||
        throw(RunnerError(:invalid_cache_encoding, "cache origin has no workload"))
    return (;
        metadata,
        configuration,
        records = filter(row -> row.name != "metadata", records),
    )
end

function _runner_cache_snapshot(
    configuration,
    metadata,
    artifact,
    input_identity,
    producer,
    versions,
)
    execution = Dict(metadata["configuration"].members)["execution_configuration"]
    return _runner_graph_snapshot_record(;
        execution,
        configuration_digest = bytes2hex(
            sha256(_canonical_json(metadata["configuration"])),
        ),
        model = configuration.model_configuration,
        generation_id = metadata["parameter_generation_id"],
        fingerprint = metadata["parameter_fingerprint_sha256"],
        input_identity,
        target_identity = nothing,
        producer,
        producer_verb = "forward",
        payload_inventory = _runner_payload_inventory(artifact; activation_cache = true),
        versions,
        phase = "forward",
        snapshot_type = "activation_cache_v1",
        payload_name = "activation_cache",
    )
end

"""Bind original producer, immutable payload and origin configuration; never follow dump reports."""
function _runner_cache_authority(request, configuration, artifacts)
    artifact = artifacts["activation_cache"]
    report = _runner_decode_producer_report(
        artifacts["activation_cache_report"],
        "activation cache report",
    )
    provenance = _runner_require_original_cache_report(report, artifact)
    decoded = _runner_cache_decode(artifact)
    origin = decoded.configuration
    input_identity =
        _runner_content_identity(_runner_producer_artifact(report.inputs, "input", "input"))
    snapshot_value = only(provenance["snapshots"])
    snapshot_value isa _JsonObject ||
        throw(_runner_producer_malformed("cache snapshot is not an object"))
    snapshot = Dict(snapshot_value.members)
    _runner_require_snapshot_versions(snapshot)
    producer = get(snapshot, "producer_identity", nothing)
    _runner_validate_snapshot_producer(producer)
    expected = _runner_cache_snapshot(
        origin,
        decoded.metadata,
        artifact,
        input_identity,
        producer,
        _runner_consumed_versions(),
    )
    _canonical_json(expected) == _canonical_json(snapshot_value) || throw(
        _runner_producer_mismatch(
            "cache snapshot identities differ from its authenticated bytes",
        ),
    )
    execution = Dict(decoded.metadata["configuration"].members)["execution_configuration"]
    _canonical_json(execution) == _canonical_json(report.execution) &&
    _same_runner_execution(
        origin.execution_configuration,
        configuration.execution_configuration,
    ) || throw(
        _runner_producer_mismatch("cache execution differs from producer or consumer"),
    )
    _runner_parameter_inventory_sha256(origin.model_configuration) ==
    _runner_parameter_inventory_sha256(configuration.model_configuration) &&
    origin.model_configuration == configuration.model_configuration ||
        throw(_runner_producer_mismatch("cache model differs from consumer"))
    if request.verb != "dump-activations"
        serialize_configuration(origin) == serialize_configuration(configuration) || throw(
            _runner_producer_mismatch("cache complete configuration differs from consumer"),
        )
        _runner_same_content(
            _runner_producer_artifact(report.inputs, "parameters", "input"),
            artifacts["parameters"].reference,
        ) || throw(_runner_producer_mismatch("cache used other parameter bytes"))
    end
    return merge(decoded, (; snapshot = snapshot_value, input_identity, producer))
end

function _runner_decode_cache_metadata(row)
    metadata = try
        raw = _payload_bytes(row)
        document = _parse_json(raw)
        _canonical_json(document) == raw ||
            throw(ConfigurationError("cache metadata is not canonical"))
        _runner_closed_object(document, _RUNNER_CACHE_METADATA_FIELDS, "cache metadata")
    catch error
        error isa Union{RunnerError,ConfigurationError} || rethrow()
        throw(RunnerError(:invalid_cache_encoding, sprint(showerror, error)))
    end
    metadata["schema"] in
    ("kamerton.julia_host_cache/v1", "kamerton.julia_reactant_cache/v1") || throw(
        RunnerError(:invalid_cache_encoding, "cache native format version is unsupported"),
    )
    for name in
        ("parameter_generation_id", "parameter_fingerprint_sha256", "integrity_digest")
        metadata[name] isa String && _is_sha256(metadata[name]) || throw(
            RunnerError(:invalid_cache_encoding, "cache metadata $name is not a digest"),
        )
    end
    return metadata
end

function _runner_require_original_cache_report(report, artifact)
    report.verb == "forward" ||
        throw(_runner_producer_mismatch("cache requires its original forward report"))
    provenance = report.provenance
    length(provenance["snapshots"]) == 1 &&
    isempty(provenance["train_steps"]) &&
    provenance["selftest"] ===
    provenance["update_evidence"] ===
    provenance["source_state_configuration_sha256"] ===
    nothing ||
        throw(_runner_producer_mismatch("cache producer has inconsistent graph provenance"))
    _runner_same_content(
        _runner_producer_artifact(report.outputs, "activation_cache", "output"),
        artifact.reference,
    ) || throw(_runner_producer_mismatch("cache is not the original producer payload"))
    return provenance
end
