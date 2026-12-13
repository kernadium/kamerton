function _runner_selftest_conversion_output!(document, row, bytes)
    document["contract_id"] == row["contract_id"] ||
        throw(RunnerError(:invalid_selftest_fixture, "scalar fixture contract differs"))
    routes = Dict(document["routes"].members)
    for route_id in sort!(collect(keys(routes)))
        route = Dict(routes[route_id].members)
        for value in route["vectors"]
            vector = Dict(value.members)
            source = parse(UInt64, vector["source_bits"]; base = 16)
            # The KAT includes destination overflow encodings. Exercise the conversion
            # product core before the ordinary finite-value admission boundary.
            if route["destination_dtype"] == "bf16"
                _append_u16!(bytes, _binary64_to_bfloat16_bits(source))
            elseif route["destination_dtype"] == "fp32"
                _append_u32!(bytes, _binary64_to_binary32_bits(source))
            else
                throw(
                    RunnerError(
                        :invalid_selftest_fixture,
                        "scalar fixture route is unsupported",
                    ),
                )
            end
        end
    end
end

function _runner_selftest_permutation_output!(document, bytes)
    for value in document["vectors"]
        vector = Dict(value.members)
        counter = Tuple(parse(UInt32, word; base = 16) for word in vector["counter_words"])
        key = Tuple(parse(UInt32, word; base = 16) for word in vector["key_words"])
        for word in philox4x32_10(counter, key)
            _append_u32!(bytes, word)
        end
    end
end

function _runner_selftest_normal_output!(context, document, bytes)
    _runner_selftest_shared_bytes(context, document["strict_math_sha256"])
    for value in document["vectors"]
        vector = Dict(value.members)
        observed = _convert_normal_word_pair(
            parse(UInt32, vector["first_word_bits"]; base = 16),
            parse(UInt32, vector["second_word_bits"]; base = 16),
        )
        observed === nothing && throw(
            RunnerError(
                :selftest_mismatch,
                "retained accepted normal word pair was rejected",
            ),
        )
        _append_u32!(bytes, reinterpret(UInt32, observed))
    end
end

function _runner_selftest_initialization_output(context, document)
    configuration_bytes =
        _runner_selftest_bytes(context.shared_root, document["configuration"])
    configuration = validate_configuration(
        parse_configuration(
            configuration_bytes;
            expected_byte_count = length(configuration_bytes),
            expected_sha256 = bytes2hex(sha256(configuration_bytes)),
        ),
    )
    input_reference = Dict(document["initialization_input"].members)
    input_bytes = _runner_selftest_bytes(context.shared_root, input_reference)
    input = decode_initialization_input(
        input_bytes;
        expected_byte_count = length(input_bytes),
        expected_sha256 = input_reference["sha256"],
    )
    sources = Tuple(
        _runner_selftest_case(context, value) for
        value in document["source_case_manifests"]
    )
    length(sources) == 2 || throw(
        RunnerError(
            :invalid_selftest_fixture,
            "initialization fixture requires both source cases",
        ),
    )
    record_reference = Dict(document["source_initialization_record"].members)
    record_bytes = _runner_selftest_bytes(context.shared_root, record_reference)
    record = decode_initialization_record(
        record_bytes;
        expected_byte_count = length(record_bytes),
        expected_sha256 = record_reference["sha256"],
    )
    record.model_sha256 == model_sha256(configuration.model_configuration) &&
    record.parameter_seed == _initialization_seed(input) || throw(
        RunnerError(
            :invalid_selftest_fixture,
            "initialization lineage differs from fixture",
        ),
    )
    for source in sources
        parameters_reference = source.artifacts["initial_parameters"]
        source.artifacts["initialization_record"]["sha256"] == record.sha256 &&
        parameters_reference["sha256"] == record.parameter_tensorpack.sha256 &&
        _runner_byte_count(
            parameters_reference["byte_count"],
            "initial parameters extent",
        ) == record.parameter_tensorpack.byte_count || throw(
            RunnerError(:invalid_selftest_fixture, "initialization source join differs"),
        )
    end
    parameters = initialize_parameters(configuration.model_configuration, input)
    return write_tensor_pack(_engine_state_records(parameters))
end

const _RUNNER_SELFTEST_ROOT = "tests/conformance/selftest-fixtures"

"""Read only an authenticated content-addressed object, with its retained finite extent."""
function _runner_selftest_bytes(root::String, identity)
    document = identity isa _JsonObject ? Dict(identity.members) : identity
    digest = _runner_sha256(document["sha256"], "selftest object")::String
    count = _runner_byte_count(document["byte_count"], "selftest object extent")
    0 < count < typemax(Int) || throw(
        RunnerError(:invalid_selftest_fixture, "selftest object extent is unsupported"),
    )
    relative = "objects/sha256/" * digest[1:2] * "/" * digest
    haskey(document, "path") &&
        document["path"] != relative &&
        throw(
            RunnerError(
                :invalid_selftest_fixture,
                "selftest object path differs from content identity",
            ),
        )
    path = _runner_resolve_path(root, relative)
    isfile(path) && filesize(path) == count || throw(
        RunnerError(
            :invalid_selftest_fixture,
            "retained selftest object is absent or has wrong extent",
        ),
    )
    bytes = open(stream -> read(stream, Int(count) + 1), path, "r")
    length(bytes) == count && bytes2hex(sha256(bytes)) == digest || throw(
        RunnerError(
            :invalid_selftest_fixture,
            "retained selftest object authentication failed",
        ),
    )
    return bytes
end

function _runner_selftest_json(bytes::Vector{UInt8})
    parsed = _parse_json(bytes)
    _canonical_json(parsed) == bytes ||
        throw(RunnerError(:invalid_selftest_fixture, "selftest JSON is not canonical"))
    return parsed
end

"""Locate answer data without redirecting source registries or changing logical references."""
function _runner_answer_directory(
    logical_root::String;
    source_root::String = _runner_repository_root(),
    configured_root = get(ENV, "KAMERTON_ANSWERS_ROOT", nothing),
)
    logical_root in
    ("docs/evidence/goldens/v1", "docs/evidence/goldens/tolerance-calibration") ||
        throw(RunnerError(:invalid_selftest_fixture, "foreign answer store"))
    root = configured_root === nothing ? source_root : configured_root
    isabspath(root) ||
        throw(RunnerError(:invalid_selftest_fixture, "answer root must be absolute"))
    directory = joinpath(root, logical_root)
    isdir(directory) && realpath(directory) == directory || throw(
        RunnerError(
            :invalid_selftest_fixture,
            "answer directory is missing or traverses a symlink",
        ),
    )
    return directory
end

function _runner_selftest_fixture_context(inventory)
    shared_root = joinpath(_runner_repository_root(), _RUNNER_SELFTEST_ROOT)
    artifacts = Dict{String,Any}()
    for value in inventory["artifacts"]
        reference = Dict(value.members)
        digest = reference["sha256"]
        haskey(artifacts, digest) && throw(
            RunnerError(:invalid_selftest_fixture, "duplicate shared fixture identity"),
        )
        artifacts[digest] = reference
    end
    suite = _runner_closed_object(
        inventory["retained_suite"],
        ("root", "manifest"),
        "retained suite",
    )
    suite["root"] == "docs/evidence/goldens/v1" ||
        throw(RunnerError(:invalid_selftest_fixture, "retained suite root differs"))
    suite_root = _runner_answer_directory(suite["root"])
    locator = Dict(suite["manifest"].members)
    manifest_identity = merge(
        locator,
        Dict(
            "path" => replace(locator["path"], suite["root"] * "/" => ""; count = 1),
            "byte_count" => string(locator["byte_count"]),
        ),
    )
    manifest = _runner_selftest_json(_runner_selftest_bytes(suite_root, manifest_identity))
    return (; shared_root, suite_root, artifacts, manifest)
end

function _runner_selftest_shared_bytes(context, digest::String)
    haskey(context.artifacts, digest) || throw(
        RunnerError(
            :invalid_selftest_fixture,
            "fixture is outside retained shared inventory",
        ),
    )
    return _runner_selftest_bytes(context.shared_root, context.artifacts[digest])
end

function _runner_selftest_common_output(context, row)
    payload =
        _runner_selftest_json(_runner_selftest_shared_bytes(context, row["input_sha256"]))
    document = Dict(payload.members)
    bytes = UInt8[]
    purpose = row["purpose"]
    if purpose == "dtype_scalar_conversion_kat"
        _runner_selftest_conversion_output!(document, row, bytes)
    elseif purpose == "random_permutation_kat"
        _runner_selftest_permutation_output!(document, bytes)
    elseif purpose == "normal_random_numbers_kat"
        _runner_selftest_normal_output!(context, document, bytes)
    elseif purpose == "initialization_kat"
        return _runner_selftest_initialization_output(context, document)

    else
        throw(RunnerError(:invalid_selftest_fixture, "unknown common fixture purpose"))
    end
    return bytes
end

const _RUNNER_SELFTEST_COMMON_OUTPUTS = (
    "dtype_scalar_conversion_kat" =>
        ("scalar_conversion", _RUNNER_PROTOCOL_CONTRACT_ID, "application/octet-stream"),
    "normal_random_numbers_kat" => (
        "normal_random_numbers",
        _RUNNER_PROTOCOL_CONTRACT_ID,
        "application/octet-stream",
    ),
    "random_permutation_kat" => (
        "random_permutation",
        _RUNNER_PROTOCOL_CONTRACT_ID,
        "application/octet-stream",
    ),
    "initialization_kat" => (
        "initial_parameters",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    ),
)

"""Selftest selected common-output triple over actual payload bytes, not the input wrapper."""
function _runner_selftest_common_identity(fixture_id, bytes)
    name, contract, media =
        only(value for (key, value) in _RUNNER_SELFTEST_COMMON_OUTPUTS if key == fixture_id)
    return Dict{String,Any}(
        "name" => name,
        "contract_id" => contract,
        "media_type" => media,
        "byte_count" => string(length(bytes)),
        "sha256" => bytes2hex(sha256(bytes)),
    )
end

function _runner_selftest_exact_result(context, row)
    comparison = _runner_closed_object(
        row["comparison"],
        ("kind", "expected_sha256"),
        "exact selftest comparison",
    )
    expected = _runner_selftest_shared_bytes(context, comparison["expected_sha256"])
    observed = _runner_selftest_common_output(context, row)
    expected_digest, observed_digest =
        bytes2hex(sha256(expected)), bytes2hex(sha256(observed))
    return Dict{String,Any}(
        "fixture_id" => row["fixture_id"],
        "comparison_kind" => "exact_bytes",
        "expected_identity" =>
            _runner_selftest_common_identity(row["fixture_id"], expected),
        "observed_identity" =>
            _runner_selftest_common_identity(row["fixture_id"], observed),
        "comparison_evidence" => Dict(
            "expected_sha256" => expected_digest,
            "observed_sha256" => observed_digest,
        ),
        "verdict" => (observed == expected ? "pass" : "fail"),
    )
end
