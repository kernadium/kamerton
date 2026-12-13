mutable struct _RunnerPublicationAdmissionToken end
const _RUNNER_PUBLICATION_ADMISSION_TOKEN = _RunnerPublicationAdmissionToken()

struct RunnerPublicationPlan
    request::RunnerRequest
    output_directory::String
    report_destination::String
    output_destinations::Tuple

    function RunnerPublicationPlan(
        request::RunnerRequest,
        output_directory::String,
        report_destination::String,
        output_destinations::Tuple,
        admission_token::_RunnerPublicationAdmissionToken,
    )
        admission_token === _RUNNER_PUBLICATION_ADMISSION_TOKEN || throw(
            RunnerError(
                :invalid_request,
                "publication-plan construction requires internal path authority",
            ),
        )
        return new(request, output_directory, report_destination, output_destinations)
    end
end

function _runner_resolve_path(base::String, declared::String)
    return normpath(isabspath(declared) ? declared : joinpath(base, declared))
end

function _runner_path_key(path::String)
    normalized = normpath(abspath(path))
    return Sys.iswindows() ? lowercase(normalized) : normalized
end

function _runner_contained_path(path::String, root::String, role::String)
    absolute_path = normpath(abspath(path))
    absolute_root = normpath(abspath(root))
    relative = relpath(absolute_path, absolute_root)
    separator = string(Base.Filesystem.path_separator)
    contained =
        relative != "." &&
        relative != ".." &&
        !isabspath(relative) &&
        !startswith(relative, "..$separator")
    contained || throw(RunnerError(:path_escape, "$role escapes output_directory"))
    return absolute_path
end

function RunnerPublicationPlan(
    request::RunnerRequest;
    request_directory::AbstractString,
    report_destination::AbstractString,
)
    _require_authenticated_runner_request(request)
    isempty(request_directory) &&
        throw(RunnerError(:invalid_request, "request_directory must be nonempty"))
    base = normpath(abspath(String(request_directory)))
    output_directory = _runner_resolve_path(base, request.output_directory)
    report = _runner_contained_path(
        _runner_resolve_path(base, String(report_destination)),
        output_directory,
        "report path",
    )
    destinations = map(request.expected_outputs) do declaration
        _runner_contained_path(
            _runner_resolve_path(base, declaration.path),
            output_directory,
            "output path",
        )
    end
    keys = [_runner_path_key(report)]
    append!(keys, map(_runner_path_key, destinations))
    length(Set(keys)) == length(keys) || throw(
        RunnerError(:invalid_request, "report and output destinations must be unique"),
    )
    return RunnerPublicationPlan(
        request,
        output_directory,
        report,
        Tuple(destinations),
        _RUNNER_PUBLICATION_ADMISSION_TOKEN,
    )
end

function _same_artifact_identity(
    reference::RunnerArtifactReference,
    declaration::Union{RunnerOutputDeclaration,RunnerArtifactReference},
)
    return reference.name == declaration.name &&
           reference.contract_id == declaration.contract_id &&
           reference.media_type == declaration.media_type &&
           reference.path == declaration.path
end

"""Prepare a public process's output root through the existing authenticated directory walk."""
function _runner_prepare_publication_root!(plan::RunnerPublicationPlan)
    ancestor = plan.output_directory
    while _runner_file_stat(ancestor; absent_ok = true) === nothing
        parent = dirname(ancestor)
        parent != ancestor || throw(
            RunnerError(:output_commit_failed, "output directory has no existing ancestor"),
        )
        ancestor = parent
    end
    identity = _runner_output_root(ancestor)
    destination = _runner_writer_destination(identity, plan.report_destination)
    _runner_ensure_parent!(identity, destination)
    return _runner_output_root(plan.output_directory)
end

"""Keep the exact operation report on stderr if its filesystem publication fails."""
function _runner_publish_process_outcome(plan, outcome, writer)
    try
        return publish_artifacts(
            plan,
            outcome.result,
            writer;
            capability_authority = outcome.authority,
        )
    catch
        println(stderr, "UNPUBLISHED_ENGINE_REPORT ", outcome.result.report_bytes)
        rethrow()
    end
end

function _same_artifact_reference(
    left::RunnerArtifactReference,
    right::RunnerArtifactReference,
)
    return _same_artifact_identity(left, right) &&
           left.byte_count == right.byte_count &&
           left.sha256 == right.sha256
end

function _runner_publication_writes(
    plan::RunnerPublicationPlan,
    result::RunnerExecutionResult,
)
    writes = RunnerArtifactWrite[]
    if result.exit_code == 0
        length(result.outputs) == length(plan.request.expected_outputs) ||
            throw(RunnerError(:output_set_mismatch, "successful output set is incomplete"))
        for index in eachindex(result.outputs)
            artifact = result.outputs[index]
            declaration = plan.request.expected_outputs[index]
            _same_artifact_identity(artifact.reference, declaration) || throw(
                RunnerError(
                    :output_set_mismatch,
                    "produced outputs do not match declaration order",
                ),
            )
            push!(
                writes,
                RunnerArtifactWrite(
                    plan.output_destinations[index],
                    _runner_bytes(artifact.bytes),
                    false,
                ),
            )
        end
    elseif !isempty(result.outputs)
        throw(RunnerError(:output_set_mismatch, "non-success cannot publish outputs"))
    end
    push!(
        writes,
        RunnerArtifactWrite(
            plan.report_destination,
            _runner_bytes(result.report_bytes),
            true,
        ),
    )
    return Tuple(writes)
end

function _authenticate_publication_receipts(writes::Tuple, receipts)
    captured = Tuple(receipts)
    length(captured) == length(writes) || throw(
        RunnerError(
            :writer_contract_violation,
            "artifact writer returned an incomplete receipt set",
        ),
    )
    for index in eachindex(writes)
        receipt = captured[index]
        receipt isa RunnerArtifactWriteReceipt || throw(
            RunnerError(
                :writer_contract_violation,
                "artifact writer returned an invalid receipt row",
            ),
        )
        write = writes[index]
        receipt.destination == write.destination &&
        receipt.byte_count == ncodeunits(write.bytes) &&
        receipt.sha256 == bytes2hex(sha256(codeunits(write.bytes))) || throw(
            RunnerError(
                :writer_contract_violation,
                "artifact writer receipt does not authenticate committed bytes",
            ),
        )
    end
    return RunnerPublicationReceipt(captured)
end

"""Publish a complete authenticated output set create-once, with the report last."""
function publish_artifacts(
    plan::RunnerPublicationPlan,
    result::RunnerExecutionResult,
    writer::AbstractRunnerArtifactWriter;
    capability_authority::Union{Nothing,RunnerCapabilityAuthority} = nothing,
)
    _require_authenticated_runner_request(plan.request)
    _authenticate_runner_result(plan.request, result, capability_authority)
    writes = _runner_publication_writes(plan, result)
    all(write -> !artifact_exists(writer, write.destination), writes) || throw(
        RunnerError(:output_commit_failed, "an artifact destination is already published"),
    )
    receipts = try
        publish_create_once!(writer, plan.output_directory, writes)
    catch error
        if error isa RunnerError
            error.code == :output_commit_failed && rethrow()
            throw(RunnerError(:writer_contract_violation, sprint(showerror, error)))
        end
        throw(RunnerError(:output_commit_failed, sprint(showerror, error)))
    end
    return _authenticate_publication_receipts(writes, receipts)
end
