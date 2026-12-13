function _require_runner_capability_request(configuration, inputs, outputs)
    isempty(configuration.members) && isempty(inputs) && length(outputs) == 1 ||
        throw(RunnerError(:invalid_request, "capabilities request shape is invalid"))
    output = outputs[1]
    output.name == "capability_evidence" &&
    output.contract_id == _RUNNER_PROTOCOL_CONTRACT_ID &&
    output.media_type == "application/json" || throw(
        RunnerError(
            :invalid_request,
            "capabilities output declaration is not the exact evidence contract",
        ),
    )
    return nothing
end

function _runner_json_string_state(byte, escaped, in_string)
    if escaped
        escaped = false
    elseif byte == UInt8('\\')
        escaped = true
    elseif byte == UInt8('"')
        in_string = false
    end
    return escaped, in_string
end

function _check_runner_json_depth(bytes::AbstractVector{UInt8})
    depth = 0
    in_string = false
    escaped = false
    for byte in bytes
        if in_string
            escaped, in_string = _runner_json_string_state(byte, escaped, in_string)
        elseif byte == UInt8('"')
            in_string = true
        elseif byte == UInt8('{') || byte == UInt8('[')
            depth += 1
            depth <= _RUNNER_MAXIMUM_JSON_DEPTH || throw(
                RunnerError(
                    :invalid_request,
                    "request JSON exceeds the 64-container depth bound",
                ),
            )
        elseif byte == UInt8('}') || byte == UInt8(']')
            depth -= 1
        end
    end
    return nothing
end

function _runner_closed_object(value, fields::Tuple, role::String)
    value isa _JsonObject ||
        throw(RunnerError(:invalid_request, "$role must be one object"))
    names = Tuple(member.first for member in value.members)
    Set(names) == Set(fields) && length(names) == length(fields) ||
        throw(RunnerError(:invalid_request, "$role fields are incomplete or unknown"))
    return Dict(value.members)
end

function _runner_string(value, role::String)
    value isa String || throw(RunnerError(:invalid_request, "$role must be a string"))
    return value
end

function _runner_array(value, role::String)
    value isa Vector || throw(RunnerError(:invalid_request, "$role must be an array"))
    return value
end

function _validate_runner_json_domain(value)
    if value isa Integer && !(value isa Bool)
        abs(big(value)) <= _MAXIMUM_SAFE_JSON_INTEGER || throw(
            RunnerError(
                :invalid_request,
                "integer is outside the RFC 8785 interoperable domain",
            ),
        )
    elseif value isa AbstractFloat
        isfinite(value) ||
            throw(RunnerError(:invalid_request, "JSON number must be finite binary64"))
    elseif value isa _JsonObject
        foreach(member -> _validate_runner_json_domain(member.second), value.members)
    elseif value isa Vector
        foreach(_validate_runner_json_domain, value)
    end
    return nothing
end

function _runner_input_reference(value)
    record = _runner_closed_object(
        value,
        ("name", "contract_id", "media_type", "path", "byte_count", "sha256"),
        "input artifact",
    )
    reference = RunnerArtifactReference(
        _runner_string(record["name"], "input name"),
        _runner_string(record["contract_id"], "input contract_id"),
        _runner_string(record["media_type"], "input media_type"),
        _runner_string(record["path"], "input path"),
        _runner_string(record["byte_count"], "input byte_count"),
        _runner_string(record["sha256"], "input sha256"),
    )
    reference.byte_count > 0 ||
        throw(RunnerError(:invalid_request, "input byte_count must be positive"))
    return reference
end

function _runner_output_declaration(value)
    record = _runner_closed_object(
        value,
        ("name", "contract_id", "media_type", "path"),
        "output declaration",
    )
    return RunnerOutputDeclaration(
        _runner_string(record["name"], "output name"),
        _runner_string(record["contract_id"], "output contract_id"),
        _runner_string(record["media_type"], "output media_type"),
        _runner_string(record["path"], "output path"),
    )
end

function _runner_unique_artifacts(values::Vector, constructor, role::String)
    captured = map(constructor, values)
    names = Set{String}()
    paths = Set{String}()
    for artifact in captured
        artifact.name in names &&
            throw(RunnerError(:invalid_request, "$role names must be unique"))
        artifact.path in paths &&
            throw(RunnerError(:invalid_request, "$role paths must be unique"))
        push!(names, artifact.name)
        push!(paths, artifact.path)
    end
    return Tuple(captured)
end

function _runner_execution(value)
    try
        return _execution_from_json(value)
    catch error
        error isa ConfigurationError || rethrow()
        # These two slots already refuse non-recipe dtypes during decoding. Preserve
        # that admission boundary while naming the same FP16 recipe refusal as the
        # ordinary process path; malformed identifiers keep their original error.
        for (field, restriction) in (
            ("master_dtype", "master_dtype must be fp32"),
            ("accumulation_dtype", "accumulation_dtype must be fp32 or fp64"),
        )
            if error.message == restriction && Dict(value.members)[field] == "fp16"
                throw(
                    RunnerError(
                        :fp16_not_in_training_recipe,
                        "fp16_not_in_training_recipe",
                    ),
                )
            end
        end
        throw(RunnerError(:invalid_request, error.message))
    end
end

function _runner_capture_request_bytes(payload::AbstractVector{UInt8})
    byte_count = try
        length(payload)
    catch
        throw(RunnerError(:invalid_request, "request byte extent is unavailable"))
    end
    1 <= byte_count <= _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT || throw(
        RunnerError(:invalid_request, "request must be nonempty and no larger than 16 MiB"),
    )
    bytes = Vector{UInt8}(payload)
    length(bytes) == byte_count || throw(
        RunnerError(:invalid_request, "request byte extent changed during bounded capture"),
    )
    length(bytes) >= 3 &&
        bytes[1:3] == UInt8[0xef, 0xbb, 0xbf] &&
        throw(RunnerError(:invalid_request, "request must not contain a UTF-8 BOM"))
    _check_runner_json_depth(bytes)
    return bytes
end

"""Parse and own one bounded strict PROTOCOL-001 request envelope."""
function parse_request(payload::AbstractVector{UInt8})
    bytes = _runner_capture_request_bytes(payload)
    document = try
        _parse_json(bytes)
    catch error
        error isa ConfigurationError || rethrow()
        throw(RunnerError(:invalid_request, error.message))
    end
    root = _runner_closed_object(
        document,
        (
            "contract_id",
            "request_id",
            "verb",
            "output_directory",
            "requested_execution",
            "allow_substitution",
            "configuration",
            "inputs",
            "expected_outputs",
        ),
        "request",
    )
    _validate_runner_json_domain(document)
    _runner_string(root["contract_id"], "contract_id") == _RUNNER_PROTOCOL_CONTRACT_ID ||
        throw(RunnerError(:unsupported_contract, "request contract_id is unsupported"))
    request_id = _runner_identifier(
        _runner_string(root["request_id"], "request_id"),
        "request_id";
        pattern = r"^[a-z0-9][a-z0-9._-]{0,127}\z",
        maximum = 128,
    )
    verb = _runner_string(root["verb"], "verb")
    verb in _RUNNER_ORDINARY_VERBS ||
        throw(RunnerError(:unknown_verb, "verb is outside the ordinary registry"))
    output_directory = _runner_artifact_path(root["output_directory"], "output_directory")
    root["allow_substitution"] isa Bool ||
        throw(RunnerError(:invalid_request, "allow_substitution must be boolean"))
    root["allow_substitution"] && throw(
        RunnerError(
            :invalid_request,
            "allow_substitution must be false for Julia runner execution",
        ),
    )
    root["configuration"] isa _JsonObject || throw(
        RunnerError(
            :invalid_request,
            "configuration must be one closed verb-specific object",
        ),
    )
    inputs = _runner_unique_artifacts(
        _runner_array(root["inputs"], "inputs"),
        _runner_input_reference,
        "input",
    )
    outputs = _runner_unique_artifacts(
        _runner_array(root["expected_outputs"], "expected_outputs"),
        _runner_output_declaration,
        "output",
    )
    _validate_runner_operation_request(verb, root["configuration"], inputs, outputs)
    canonical = _canonical_json(document)
    configuration = _canonical_json(root["configuration"])
    return RunnerRequest(
        request_id,
        verb,
        output_directory,
        _runner_execution(root["requested_execution"]),
        root["allow_substitution"],
        _runner_owned_bytes(configuration),
        inputs,
        outputs,
        _runner_owned_bytes(canonical),
        bytes2hex(sha256(canonical)),
        _RUNNER_REQUEST_ADMISSION_TOKEN,
    )
end

function _validate_runner_operation_request(
    verb::String,
    configuration::_JsonObject,
    inputs::Tuple,
    outputs::Tuple,
)
    if verb == "capabilities"
        _require_runner_capability_request(configuration, inputs, outputs)
    elseif verb == "selftest"
        isempty(configuration.members) && isempty(inputs) && isempty(outputs) ||
            throw(RunnerError(:invalid_request, "selftest request shape is invalid"))
    end
    return nothing
end

parse_request(::Any) =
    throw(RunnerError(:invalid_request, "request payload must be exact bytes"))
