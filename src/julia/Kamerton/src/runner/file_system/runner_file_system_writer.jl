function _runner_stage_artifact!(
    writer::FileSystemRunnerArtifactWriter,
    root::_RunnerDirectoryIdentity,
    write::RunnerArtifactWrite,
)
    parent = _runner_ensure_parent!(root, write.destination)
    staging_path, stream = mktemp(parent; cleanup = false)
    initial = stat(stream)
    stage_error = nothing
    try
        written = Base.write(stream, codeunits(write.bytes))
        written == ncodeunits(write.bytes) ||
            error("artifact staging wrote an incomplete extent")
        flush(stream)
        _runner_sync_file(stream)
    catch error
        stage_error = error
    finally
        try
            close(stream)
        catch error
            stage_error === nothing && (stage_error = error)
        end
    end
    if stage_error !== nothing
        cleanup = _runner_remove_created_path!(
            writer.operations,
            staging_path,
            initial.device,
            initial.inode,
        )
        manual = cleanup === :manual ? (staging_path,) : ()
        throw(
            RunnerError(
                :output_commit_failed,
                _runner_with_recovery_paths(
                    "artifact staging failed: $(sprint(showerror, stage_error))";
                    manual_recovery_paths = manual,
                ),
            ),
        )
    end
    artifact = _RunnerStagedArtifact(
        write.destination,
        staging_path,
        UInt64(ncodeunits(write.bytes)),
        bytes2hex(sha256(codeunits(write.bytes))),
        initial.device,
        initial.inode,
        write.is_report,
        false,
        false,
    )
    try
        _runner_before_stage_authentication!(writer.operations, artifact)
        _runner_authenticate_file(staging_path, artifact, "staged artifact")
    catch error
        cleanup = _runner_remove_owned_path!(writer.operations, staging_path, artifact)
        manual = cleanup === :manual ? (staging_path,) : ()
        throw(
            RunnerError(
                :output_commit_failed,
                _runner_with_recovery_paths(
                    sprint(showerror, error);
                    manual_recovery_paths = manual,
                ),
            ),
        )
    end
    return artifact
end

function _runner_remove_owned_path!(
    operations::_AbstractRunnerFileOperations,
    path::String,
    artifact::_RunnerStagedArtifact,
)
    return _runner_remove_verified_path!(
        _ -> _runner_path_matches_identity(path, artifact),
        operations,
        path,
    )
end

_runner_push_unique!(paths::Vector{String}, path::String) =
    (path in paths || push!(paths, path); nothing)

function _runner_cleanup_destination!(
    operations::_AbstractRunnerFileOperations,
    artifact::_RunnerStagedArtifact,
    recovered::Vector{String},
    manual::Vector{String},
)
    artifact.publication_attempted || return :absent
    status = _runner_remove_owned_path!(operations, artifact.destination, artifact)
    status === :removed && _runner_push_unique!(recovered, artifact.destination)
    status === :manual &&
        artifact.published &&
        _runner_push_unique!(manual, artifact.destination)
    return status
end

function _runner_cleanup_publication!(
    writer::FileSystemRunnerArtifactWriter,
    artifacts::Vector{_RunnerStagedArtifact},
)
    recovered = String[]
    manual = String[]
    report_index = findfirst(artifact -> artifact.is_report, artifacts)
    preserve_outputs = false
    if report_index !== nothing
        report = artifacts[report_index]
        status = _runner_cleanup_destination!(writer.operations, report, recovered, manual)
        if status === :manual && report.publication_attempted
            _runner_push_unique!(manual, report.destination)
            preserve_outputs = true
        end
    end
    for artifact in artifacts
        artifact.is_report && continue
        if preserve_outputs
            _runner_push_unique!(manual, artifact.destination)
        else
            _runner_cleanup_destination!(writer.operations, artifact, recovered, manual)
        end
    end
    for artifact in artifacts
        status =
            _runner_remove_owned_path!(writer.operations, artifact.staging_path, artifact)
        status === :manual && _runner_push_unique!(manual, artifact.staging_path)
    end
    return _RunnerCleanupResult(Tuple(recovered), Tuple(manual))
end

function _runner_publication_failure(error, cleanup::_RunnerCleanupResult)
    recovered = collect(cleanup.recovered_published_paths)
    manual = collect(cleanup.manual_recovery_paths)
    message = "artifact-set create-once publication failed: $(sprint(showerror, error))"
    return RunnerError(
        :output_commit_failed,
        _runner_with_recovery_paths(
            message;
            recovered_published_paths = Tuple(recovered),
            manual_recovery_paths = Tuple(manual),
        ),
    )
end

function _runner_validate_writes(root::_RunnerDirectoryIdentity, writes::Tuple)
    !isempty(writes) && all(write -> write isa RunnerArtifactWrite, writes) || throw(
        RunnerError(
            :output_commit_failed,
            "artifact writer requires a nonempty tuple of exact writes",
        ),
    )
    count(write -> write.is_report, writes) == 1 && last(writes).is_report || throw(
        RunnerError(
            :output_commit_failed,
            "artifact writer requires exactly one report in final position",
        ),
    )
    destinations = map(writes) do write
        _runner_writer_destination(root, write.destination)
    end
    keys = map(_runner_path_key, destinations)
    length(Set(keys)) == length(keys) || throw(
        RunnerError(:output_commit_failed, "artifact writer destinations must be unique"),
    )
    return Tuple(
        RunnerArtifactWrite(
            destinations[index],
            _runner_bytes(writes[index].bytes),
            writes[index].is_report,
        ) for index in eachindex(writes)
    )
end

function _runner_require_fresh_staged_destination!(
    root::_RunnerDirectoryIdentity,
    artifact::_RunnerStagedArtifact,
)
    _runner_require_current_root(root)
    _runner_ensure_parent!(root, artifact.destination)
    _runner_authenticate_file(artifact.staging_path, artifact, "staged artifact")
    _runner_file_stat(artifact.destination; absent_ok = true) === nothing || throw(
        RunnerError(
            :output_commit_failed,
            "artifact destination must be fresh: $(artifact.destination)",
        ),
    )
    return nothing
end

function _runner_publish_artifact!(
    writer::FileSystemRunnerArtifactWriter,
    root::_RunnerDirectoryIdentity,
    artifact::_RunnerStagedArtifact,
)
    _runner_require_fresh_staged_destination!(root, artifact)
    artifact.publication_attempted = true
    _runner_link_create_once!(
        writer.operations,
        artifact.staging_path,
        artifact.destination,
    )
    artifact.published = true
    _runner_authenticate_file(artifact.destination, artifact, "published artifact")
    status = _runner_remove_owned_path!(writer.operations, artifact.staging_path, artifact)
    status === :removed || throw(
        RunnerError(
            :output_commit_failed,
            "published artifact left an unauthenticated staging path",
        ),
    )
    return nothing
end

function artifact_exists(
    writer::FileSystemRunnerArtifactWriter,
    destination::AbstractString,
)
    return lock(writer.lock) do
        _runner_file_stat(normpath(abspath(String(destination))); absent_ok = true) !==
        nothing
    end
end

function publish_create_once!(
    writer::FileSystemRunnerArtifactWriter,
    output_directory::AbstractString,
    writes::Tuple,
)
    return lock(writer.lock) do
        root = _runner_output_root(output_directory)
        captured = _runner_validate_writes(root, writes)
        artifacts = _RunnerStagedArtifact[]
        try
            for write in captured
                push!(artifacts, _runner_stage_artifact!(writer, root, write))
            end
            for artifact in artifacts
                _runner_require_fresh_staged_destination!(root, artifact)
            end
            for artifact in artifacts
                _runner_publish_artifact!(writer, root, artifact)
            end
            for artifact in artifacts
                _runner_authenticate_file(
                    artifact.destination,
                    artifact,
                    "published artifact",
                )
            end
            return Tuple(
                RunnerArtifactWriteReceipt(
                    artifact.destination,
                    artifact.byte_count,
                    artifact.sha256,
                ) for artifact in artifacts
            )
        catch error
            cleanup = _runner_cleanup_publication!(writer, artifacts)
            throw(_runner_publication_failure(error, cleanup))
        end
    end
end
