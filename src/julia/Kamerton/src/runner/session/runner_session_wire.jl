# PROTOCOL-001 ordinary sessions: four-byte big-endian length, then canonical JSON.
# Framing retains ordinary request bounds; forward and cyclic train have their own session allowances.
_runner_session_usage(message) = RunnerError(:invalid_request, message)
_runner_session_io(message) = RunnerError(:input_digest_mismatch, message)

function _runner_session_read_exact(input::IO, count::Int)
    bytes = read(input, count)
    length(bytes) == count || throw(_runner_session_io("session frame is truncated"))
    return bytes
end

function _runner_session_read_frame(input)
    prefix = _runner_session_read_exact(input, 4)
    count = foldl((value, byte) -> (value << 8) | Int(byte), prefix; init = 0)
    1 <= count <= _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT ||
        throw(_runner_session_io("session frame length is outside the request bound"))
    return _runner_session_read_exact(input, count)
end

function _runner_session_write_frame(output::IO, value)
    bytes = _canonical_json(value)
    return _runner_session_write_bytes(output, bytes)
end

function _runner_session_write_bytes(output::IO, bytes)
    count = length(bytes)
    1 <= count <= _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT ||
        throw(_runner_session_io("session response exceeds the request bound"))
    write(output, UInt8[(count >> shift) % UInt8 for shift in (24, 16, 8, 0)])
    write(output, bytes)
    flush(output)
    return nothing
end

function _runner_session_object(bytes)
    document = try
        _check_runner_json_depth(bytes)
        _parse_json(bytes)
    catch error
        error isa Union{ConfigurationError,RunnerError} || rethrow()
        throw(_runner_session_io("session frame JSON is malformed"))
    end
    document isa _JsonObject && _canonical_json(document) == bytes ||
        throw(_runner_session_io("session frame must be one canonical JSON object"))
    return document
end

function _runner_session_integer(value, minimum, maximum)
    value isa Integer && !(value isa Bool) && minimum <= value <= maximum ||
        throw(_runner_session_usage("session integer is outside its exact domain"))
    return Int(value)
end

function _runner_session_open(bytes)
    document = _runner_session_object(bytes)
    fields = _runner_closed_object(
        document,
        ("kind", "request", "sequence", "session_id", "session_work_limit"),
        "session OPEN",
    )
    fields["kind"] == "open" ||
        throw(_runner_session_usage("session starts with OPEN sequence zero"))
    _runner_session_integer(fields["sequence"], 0, 0)
    nonce = fields["session_id"]
    nonce isa String && occursin(r"^[0-9a-f]{32}\z", nonce) ||
        throw(_runner_session_usage("session nonce is malformed"))
    fields["request"] isa _JsonObject ||
        throw(_runner_session_usage("session OPEN requires an ordinary request"))
    # Canonical framing fixes the embedded slice. Keep the received bytes, not a DTO rewrite.
    prefix = collect(codeunits("{\"kind\":\"open\",\"request\":"))
    request_bytes = _canonical_json(fields["request"])
    last_byte = length(prefix) + length(request_bytes)
    bytes[1:length(prefix)] == prefix &&
    bytes[(length(prefix)+1):last_byte] == request_bytes ||
        throw(_runner_session_io("session embedded request bytes differ"))
    request = parse_request(bytes[(length(prefix)+1):last_byte])
    allow_session_limit =
        request.verb == "forward" ||
        (request.verb == "train" && _runner_has_train_sequence_control(request))
    limit = _runner_session_integer(
        fields["session_work_limit"],
        1,
        allow_session_limit ? _RUNNER_MAXIMUM_SESSION_SEQUENCE_COUNT :
        _RUNNER_MAXIMUM_FORWARD_COUNT,
    )
    return (; request, nonce, limit)
end

function _runner_session_command(bytes, sequence, remaining)
    document = _runner_session_object(bytes)
    fields = Dict(document.members)
    get(fields, "sequence", nothing) == sequence ||
        throw(_runner_session_usage("session controls must increment sequence exactly"))
    _runner_session_integer(fields["sequence"], 1, _MAXIMUM_SAFE_JSON_INTEGER)
    kind = get(fields, "kind", nothing)
    if kind == "run"
        _runner_closed_object(document, ("kind", "sequence", "work_count"), "RUN")
        count = _runner_session_integer(fields["work_count"], 1, remaining)
        return (; kind, count)
    end
    kind in ("empty", "finish") ||
        throw(_runner_session_usage("session control kind is unknown"))
    _runner_closed_object(document, ("kind", "sequence"), "session control")
    return (; kind, count = 0)
end
