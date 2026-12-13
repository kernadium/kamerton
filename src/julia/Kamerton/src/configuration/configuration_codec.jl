struct ParsedConfiguration{ByteCount}
    payload::NTuple{ByteCount,UInt8}
    expected_sha256::String
end

configuration_sha256(payload::AbstractVector{UInt8}) = bytes2hex(sha256(payload))

function _authenticate_configuration(
    payload::AbstractVector{UInt8},
    expected_byte_count,
    expected_sha256,
)
    expected_byte_count isa Integer &&
    !(expected_byte_count isa Bool) &&
    expected_byte_count >= 0 ||
        throw(ConfigurationError("expected_byte_count must be a nonnegative exact integer"))
    expected_sha256 isa AbstractString && occursin(r"^[0-9a-f]{64}\z", expected_sha256) ||
        throw(ConfigurationError("expected_sha256 must be a lowercase SHA-256"))
    length(payload) == expected_byte_count ||
        throw(ConfigurationError("configuration byte count mismatch"))
    configuration_sha256(payload) == expected_sha256 ||
        throw(ConfigurationError("configuration SHA-256 mismatch"))
    length(payload) >= 3 &&
        payload[1:3] == UInt8[0xef, 0xbb, 0xbf] &&
        throw(ConfigurationError("configuration must not have a UTF-8 BOM"))
    return nothing
end

function parse_configuration(
    payload::AbstractVector{UInt8};
    expected_byte_count,
    expected_sha256,
)
    bytes = Vector{UInt8}(payload)
    _authenticate_configuration(bytes, expected_byte_count, expected_sha256)
    document = _parse_configuration_document(bytes)
    _configuration_contract_identity(document) == CONFIGURATION_CONTRACT_ID ||
        throw(ConfigurationError("configuration contract_id is unsupported"))
    return ParsedConfiguration(Tuple(bytes), String(expected_sha256))
end

function _parse_configuration_document(payload::AbstractVector{UInt8})
    document = _parse_json(payload)
    _canonical_json(document) == payload ||
        throw(ConfigurationError("configuration bytes must be canonical RFC 8785 JSON"))
    document isa _JsonObject ||
        throw(ConfigurationError("configuration must be one JSON object"))
    return document
end

function _configuration_contract_identity(document::_JsonObject)
    for (name, value) in document.members
        name == "contract_id" && return value
    end
    return nothing
end

function validate_configuration(parsed::ParsedConfiguration)
    payload = collect(UInt8, parsed.payload)
    _authenticate_configuration(payload, length(payload), parsed.expected_sha256)
    root = _closed_object(
        _parse_configuration_document(payload),
        (
            "contract_id",
            "execution_configuration",
            "model_configuration",
            "workload_configuration",
            "optimizer_configuration",
        ),
        "configuration",
    )
    root["contract_id"] == CONFIGURATION_CONTRACT_ID ||
        throw(ConfigurationError("configuration contract_id is unsupported"))
    record = ConfigurationRecord(
        contract_id = CONFIGURATION_CONTRACT_ID,
        model_configuration = _model_from_json(root["model_configuration"]),
        workload_configuration = _workload_from_json(root["workload_configuration"]),
        optimizer_configuration = _optimizer_from_json(root["optimizer_configuration"]),
        execution_configuration = _execution_from_json(root["execution_configuration"]),
    )
    serialize_configuration(record) == payload ||
        throw(ConfigurationError("configuration bytes do not match typed values"))
    return record
end

validate_configuration(::Any) =
    throw(ConfigurationError("parsed configuration must come from parse_configuration"))

function _closed_object(value, expected_fields::Tuple, role::String)
    value isa _JsonObject || throw(ConfigurationError("$role must be one closed object"))
    observed = Set(member.first for member in value.members)
    observed == Set(expected_fields) ||
        throw(ConfigurationError("$role fields are incomplete or unknown"))
    return Dict(value.members)
end

function _json_integer(value, role::String)
    value isa Integer && !(value isa Bool) ||
        throw(ConfigurationError("$role must be an exact JSON integer"))
    abs(big(value)) <= _MAXIMUM_SAFE_JSON_INTEGER ||
        throw(ConfigurationError("$role is an unsafe JSON integer"))
    return value
end

function _json_float(value, role::String)
    if value isa Integer && !(value isa Bool)
        abs(big(value)) <= _MAXIMUM_SAFE_JSON_INTEGER ||
            throw(ConfigurationError("$role is an unsafe JSON integer"))
    elseif !(value isa AbstractFloat)
        throw(ConfigurationError("$role must be an exact JSON number"))
    end
    result = Float64(value)
    isfinite(result) || throw(ConfigurationError("$role must be finite"))
    return result
end

function _json_string(value, role::String)
    value isa String || throw(ConfigurationError("$role must be a string"))
    return value
end

function _parse_parameter_seed(value)
    text = _json_string(value, "parameter_seed")
    occursin(r"^0x[0-9a-f]{16}\z", text) ||
        throw(ConfigurationError("parameter_seed must be 0x plus 16 lowercase hex digits"))
    return parse(UInt64, text[3:end]; base = 16)
end

serialize_configuration(::Any) =
    throw(ConfigurationError("configuration record must use its exact type"))

configuration_sha256(::Any) =
    throw(ConfigurationError("configuration payload must be exact bytes"))

parse_configuration(::Any; expected_byte_count, expected_sha256) =
    throw(ConfigurationError("configuration payload must be exact bytes"))

function _model_from_json(value)
    document = _closed_object(
        value,
        (
            "block_count",
            "input_width",
            "intermediate_width",
            "model_width",
            "output_bias",
            "output_width",
            "rms_epsilon",
        ),
        "model_configuration",
    )
    document["output_bias"] isa Bool ||
        throw(ConfigurationError("output_bias must be an exact boolean"))
    return ModelConfiguration(
        input_width = _json_integer(document["input_width"], "input_width"),
        model_width = _json_integer(document["model_width"], "model_width"),
        intermediate_width = _json_integer(
            document["intermediate_width"],
            "intermediate_width",
        ),
        block_count = _json_integer(document["block_count"], "block_count"),
        output_width = _json_integer(document["output_width"], "output_width"),
        output_bias = document["output_bias"],
        rms_epsilon = _json_float(document["rms_epsilon"], "rms_epsilon"),
    )
end

function _workload_from_json(value)
    value === nothing && return nothing
    document =
        _closed_object(value, ("batch_size", "loss_identity"), "workload_configuration")
    loss = document["loss_identity"]
    return WorkloadConfiguration(
        batch_size = _json_integer(document["batch_size"], "batch_size"),
        loss_identity = loss === nothing ? nothing : _json_string(loss, "loss_identity"),
    )
end

function _optimizer_from_json(value)
    value === nothing && return nothing
    document = _closed_object(
        value,
        (
            "beta_one",
            "beta_two",
            "learning_rate",
            "optimizer_epsilon",
            "optimizer_variant",
            "variant_payload",
            "weight_decay",
        ),
        "training optimizer configuration",
    )
    variant_payload = _closed_object(document["variant_payload"], (), "variant_payload")
    isempty(variant_payload) ||
        throw(ConfigurationError("variant_payload must be the empty closed record"))
    return OptimizerConfiguration(
        variant_payload = OptimizerVariantPayload(),
        optimizer_variant = _json_string(
            document["optimizer_variant"],
            "optimizer_variant",
        ),
        learning_rate = _json_float(document["learning_rate"], "learning_rate"),
        beta_one = _json_float(document["beta_one"], "beta_one"),
        beta_two = _json_float(document["beta_two"], "beta_two"),
        optimizer_epsilon = _json_float(document["optimizer_epsilon"], "optimizer_epsilon"),
        weight_decay = _json_float(document["weight_decay"], "weight_decay"),
    )
end

function _execution_from_json(value)
    document = _closed_object(
        value,
        (
            "accumulation_dtype",
            "backend_id",
            "compute_dtype",
            "configuration_id",
            "device_id",
            "engine_id",
            "master_dtype",
            "materialization_permission",
            "provider_id",
            "storage_dtype",
            "target_id",
        ),
        "execution_configuration",
    )
    return ExecutionConfiguration(
        engine_id = _json_string(document["engine_id"], "engine_id"),
        backend_id = _json_string(document["backend_id"], "backend_id"),
        provider_id = _json_string(document["provider_id"], "provider_id"),
        configuration_id = _json_string(document["configuration_id"], "configuration_id"),
        target_id = _json_string(document["target_id"], "target_id"),
        device_id = _json_string(document["device_id"], "device_id"),
        master_dtype = _json_string(document["master_dtype"], "master_dtype"),
        compute_dtype = _json_string(document["compute_dtype"], "compute_dtype"),
        accumulation_dtype = _json_string(
            document["accumulation_dtype"],
            "accumulation_dtype",
        ),
        storage_dtype = _json_string(document["storage_dtype"], "storage_dtype"),
        materialization_permission = _json_string(
            document["materialization_permission"],
            "materialization_permission",
        ),
    )
end

function serialize_configuration(record::ConfigurationRecord)
    model = record.model_configuration
    optimizer = record.optimizer_configuration
    workload = record.workload_configuration
    execution = record.execution_configuration
    model_document = Dict{String,Any}(
        "block_count" => model.block_count,
        "input_width" => model.input_width,
        "intermediate_width" => model.intermediate_width,
        "model_width" => model.model_width,
        "output_bias" => model.output_bias,
        "output_width" => model.output_width,
        "rms_epsilon" => model.rms_epsilon,
    )
    optimizer_document = if optimizer === nothing
        nothing
    else
        Dict{String,Any}(
            "beta_one" => optimizer.beta_one,
            "beta_two" => optimizer.beta_two,
            "learning_rate" => optimizer.learning_rate,
            "optimizer_epsilon" => optimizer.optimizer_epsilon,
            "optimizer_variant" => String(optimizer.optimizer_variant),
            "variant_payload" => Dict{String,Any}(),
            "weight_decay" => optimizer.weight_decay,
        )
    end
    workload_document = if workload === nothing
        nothing
    else
        loss_identity = workload.loss_identity
        Dict{String,Any}(
            "batch_size" => workload.batch_size,
            "loss_identity" =>
                loss_identity === nothing ? nothing : String(loss_identity),
        )
    end
    execution_document = _execution_object(execution)
    payload = _canonical_json(
        Dict{String,Any}(
            "contract_id" => CONFIGURATION_CONTRACT_ID,
            "execution_configuration" => execution_document,
            "model_configuration" => model_document,
            "workload_configuration" => workload_document,
            "optimizer_configuration" => optimizer_document,
        ),
    )
    length(payload) >= 3 &&
        payload[1:3] == UInt8[0xef, 0xbb, 0xbf] &&
        throw(ConfigurationError("canonical configuration has a UTF-8 BOM"))
    !isempty(payload) &&
        payload[end] == UInt8('\n') &&
        throw(ConfigurationError("canonical configuration has a trailing newline"))
    return payload
end

"""One execution DTO projection shared by configuration serialization and declared routes."""
function _execution_object(execution::ExecutionConfiguration)
    return Dict{String,Any}(
        "accumulation_dtype" => String(execution.accumulation_dtype),
        "backend_id" => execution.backend_id,
        "compute_dtype" => String(execution.compute_dtype),
        "configuration_id" => execution.configuration_id,
        "device_id" => execution.device_id,
        "engine_id" => execution.engine_id,
        "master_dtype" => String(execution.master_dtype),
        "materialization_permission" => execution.materialization_permission,
        "provider_id" => execution.provider_id,
        "storage_dtype" => String(execution.storage_dtype),
        "target_id" => execution.target_id,
    )
end

"""Canonical current model identity, without workload, seed, or execution identity."""
function model_identity_bytes(model::ModelConfiguration)
    return _canonical_json(
        Dict{String,Any}(
            "projection_name" => "model_sha256",
            "model_graph_semantics_id" => "residual_swiglu_mlp_v1",
            "input_width" => model.input_width,
            "model_width" => model.model_width,
            "intermediate_width" => model.intermediate_width,
            "block_count" => model.block_count,
            "output_width" => model.output_width,
            "output_bias" => model.output_bias,
            "rms_epsilon" => model.rms_epsilon,
        ),
    )
end

model_sha256(model::ModelConfiguration) = bytes2hex(sha256(model_identity_bytes(model)))
