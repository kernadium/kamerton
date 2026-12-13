const _RUNNER_PROTOCOL_CONTRACT_ID = "kamerton:engine_protocol:1.0"
const _RUNNER_ORDERED_BATCH_CONTRACT_ID = "kamerton:ordered-batch:1.0"
const _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT = 16 * 1024 * 1024
const _RUNNER_MAXIMUM_JSON_DEPTH = 64
const _RUNNER_MAXIMUM_BATCH_ITEM_COUNT = 1024
const _RUNNER_ORDINARY_VERBS = (
    "capabilities",
    "init",
    "forward",
    "backward",
    "backward-from-cache",
    "apply-optimizer",
    "train-step",
    "train",
    "inspect",
    "reset-neurons",
    "dump-activations",
    "selftest",
)

_runner_owned_bytes(bytes::AbstractVector{UInt8}) = String(copy(Vector{UInt8}(bytes)))
_runner_bytes(bytes::String) = collect(codeunits(bytes))

function _runner_identifier(value, role::String; pattern::Regex, maximum = nothing)
    value isa AbstractString ||
        throw(RunnerError(:invalid_request, "$role must be a string"))
    text = String(value)::String
    !isempty(text) &&
    (maximum === nothing || ncodeunits(text) <= maximum) &&
    isascii(text) &&
    occursin(pattern, text) ||
        throw(RunnerError(:invalid_request, "$role is not canonical"))
    return text
end

function _runner_contract_id(value, role::String)
    return _runner_identifier(
        value,
        role;
        pattern = r"^kamerton:[a-z][a-z0-9_]*:(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\z",
    )
end

function _runner_media_type(value, role::String)
    return _runner_identifier(
        value,
        role;
        pattern = r"^[a-z0-9][a-z0-9.+-]*/[a-z0-9][a-z0-9.+-]*\z",
    )
end

function _runner_sha256(value, role::String)
    value isa AbstractString && occursin(r"^[0-9a-f]{64}\z", value) ||
        throw(RunnerError(:invalid_request, "$role must be lowercase SHA-256"))
    return String(value)::String
end

function _runner_byte_count(value, role::String)
    value isa AbstractString ||
        throw(RunnerError(:invalid_request, "$role must be a string"))
    text = String(value)::String
    occursin(r"^(?:0|[1-9][0-9]*)\z", text) ||
        throw(RunnerError(:invalid_request, "$role is not canonical unsigned decimal"))
    return try
        parse(UInt64, text)
    catch
        throw(RunnerError(:invalid_request, "$role exceeds uint64"))
    end
end

function _runner_artifact_path(value, role::String)
    value isa AbstractString ||
        throw(RunnerError(:invalid_request, "$role must be a string"))
    path = String(value)::String
    !isempty(strip(path)) && !occursin('\0', path) ||
        throw(RunnerError(:invalid_request, "$role must be nonempty"))
    return path
end
