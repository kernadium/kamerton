"""Authenticate the harness's existing source carrier against the consumed runtime context."""
function _runner_session_source(base::String)
    try
        return _runner_session_source_carrier(base)
    catch error
        error isa Union{RunnerError,ConfigurationError,SystemError,Base.IOError} ||
            rethrow()
        throw(
            _runner_session_io(
                "session source admission failed: $(sprint(showerror, error))",
            ),
        )
    end
end

"""Read bounded source bytes only after authenticating their reference and file custody."""
function _runner_session_source_bytes(base::String)
    reference_bytes = collect(codeunits(get(ENV, "KAMERTON_SOURCE_BINDING_REFERENCE", "")))
    length(reference_bytes) <= _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT ||
        throw(_runner_session_io("session source reference is oversized"))
    reference = _runner_closed_object(
        _runner_session_object(reference_bytes),
        ("path", "byte_count", "sha256"),
        "session source reference",
    )
    reference["path"] == "source-binding.json" ||
        throw(_runner_session_io("session source carrier basename differs"))
    count = _runner_session_integer(
        reference["byte_count"],
        1,
        _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT,
    )
    path = joinpath(base, "source-binding.json")
    _runner_reject_symbolic_link_ancestors(path)
    isfile(path) || throw(_runner_session_io("session source carrier is not a file"))
    bytes = open(path, "r") do input
        read(input, count + 1)
    end
    length(bytes) == count && bytes2hex(sha256(bytes)) == reference["sha256"] ||
        throw(_runner_session_io("session source carrier identity differs"))
    return bytes
end

function _runner_session_source_carrier(base::String)
    bytes = _runner_session_source_bytes(base)
    carrier = _runner_session_object(bytes)
    fields = _runner_closed_object(
        carrier,
        (
            "source_commit",
            "source_tree",
            "source_object_format",
            "source_input_paths",
            "spec_versions",
            "file_format_versions",
            "protocol_versions",
        ),
        "session source carrier",
    )
    context = _runner_source_context()
    fields["source_commit"] == context.commit && fields["source_tree"] == context.tree ||
        throw(_runner_session_io("session source carrier differs from consumed source"))
    expected_format = length(context.tree) == 40 ? "sha1" : "sha256"
    fields["source_object_format"] == expected_format ||
        throw(_runner_session_io("session source object format differs"))
    paths = fields["source_input_paths"]
    paths isa Vector && !isempty(paths) && all(path -> path isa String, paths) ||
        throw(_runner_session_io("session source input declaration is absent"))
    # The version reader deliberately accepts only its three category fields,
    # not the source identity fields that this complete carrier also authenticates.
    versions = _JsonObject(
        Pair{String,Any}[
            String(category) => fields[String(category)] for
            category in keys(_RUNNER_CONSUMED_VERSION_KEYS)
        ],
    )
    _runner_require_version_maps(versions; exact = false)
    return carrier
end

function _runner_session_report_reference(plan, base)
    path = plan.report_destination
    _runner_reject_symbolic_link_ancestors(path)
    isfile(path) || throw(_runner_session_io("committed session report is absent"))
    bytes = open(path, "r") do input
        read(input, _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT + 1)
    end
    length(bytes) <= _RUNNER_MAXIMUM_REQUEST_BYTE_COUNT ||
        throw(_runner_session_io("committed session report exceeds its bound"))
    _runner_contained_path(path, base, "session report")
    return Dict{String,Any}(
        "name" => "report",
        "contract_id" => _RUNNER_PROTOCOL_CONTRACT_ID,
        "media_type" => "application/json",
        "path" => relpath(path, base),
        "byte_count" => string(length(bytes)),
        "sha256" => bytes2hex(sha256(bytes)),
    )
end
