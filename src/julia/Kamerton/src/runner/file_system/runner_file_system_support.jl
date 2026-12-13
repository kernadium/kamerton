abstract type _AbstractRunnerFileOperations end

struct _NativeRunnerFileOperations <: _AbstractRunnerFileOperations end

function _runner_link_create_once!(
    ::_NativeRunnerFileOperations,
    source::String,
    destination::String,
)
    Base.Filesystem.hardlink(source, destination)
    return nothing
end
_runner_remove_path!(::_NativeRunnerFileOperations, path::String) = (rm(path); nothing)

"""
Runner-internal filesystem implementation of the artifact-writer transaction.

Artifact bytes are staged in verified siblings and synced before create-once publication. Directory
entry durability across power loss is not claimed. Path authentication is point-in-time protection
for a cooperative workspace, not an atomic defense against an active same-principal path swap.
"""
struct FileSystemRunnerArtifactWriter{Operations<:_AbstractRunnerFileOperations} <:
       AbstractRunnerArtifactWriter
    lock::ReentrantLock
    operations::Operations
end

FileSystemRunnerArtifactWriter() =
    FileSystemRunnerArtifactWriter(ReentrantLock(), _NativeRunnerFileOperations())
FileSystemRunnerArtifactWriter(operations::_AbstractRunnerFileOperations) =
    FileSystemRunnerArtifactWriter(ReentrantLock(), operations)

mutable struct _RunnerStagedArtifact
    destination::String
    staging_path::String
    byte_count::UInt64
    sha256::String
    device::UInt64
    inode::UInt64
    is_report::Bool
    publication_attempted::Bool
    published::Bool
end

struct _RunnerDirectoryIdentity
    path::String
    device::UInt64
    inode::UInt64
end

struct _RunnerCleanupResult
    recovered_published_paths::Tuple{Vararg{String}}
    manual_recovery_paths::Tuple{Vararg{String}}
end

_runner_before_stage_authentication!(
    ::_AbstractRunnerFileOperations,
    ::_RunnerStagedArtifact,
) = nothing

function _runner_file_stat(path::String; absent_ok::Bool = false)
    observed = lstat(path)
    observed.ioerrno == 0 && return observed
    absent_ok && observed.ioerrno == Base.UV_ENOENT && return nothing
    throw(RunnerError(:output_commit_failed, "artifact path could not be inspected: $path"))
end

function _runner_require_directory(path::String, role::String)
    observed = _runner_file_stat(path)
    isdir(observed) && !islink(observed) || throw(
        RunnerError(
            :output_commit_failed,
            "$role must be a non-symbolic-link directory: $path",
        ),
    )
    return observed
end

function _runner_reject_symbolic_link_ancestors(path::String)
    current = normpath(abspath(path))
    while true
        observed = _runner_file_stat(current)
        !islink(observed) || throw(
            RunnerError(
                :output_commit_failed,
                "artifact path traverses a symbolic link: $path",
            ),
        )
        parent = dirname(current)
        parent == current && return nothing
        current = parent
    end
end

function _runner_output_root(output_directory::AbstractString)
    root = normpath(abspath(String(output_directory)))
    _runner_reject_symbolic_link_ancestors(root)
    observed = _runner_require_directory(root, "output_directory")
    return _RunnerDirectoryIdentity(root, observed.device, observed.inode)
end

function _runner_require_current_root(root::_RunnerDirectoryIdentity)
    observed = _runner_require_directory(root.path, "output_directory")
    observed.device == root.device && observed.inode == root.inode || throw(
        RunnerError(
            :output_commit_failed,
            "output_directory identity changed during publication: $(root.path)",
        ),
    )
    return nothing
end

function _runner_writer_destination(
    root::_RunnerDirectoryIdentity,
    destination::AbstractString,
)
    absolute = normpath(abspath(String(destination)))
    relative = relpath(absolute, root.path)
    separator = string(Base.Filesystem.path_separator)
    relative != "." &&
    relative != ".." &&
    !isabspath(relative) &&
    !startswith(relative, "..$separator") || throw(
        RunnerError(
            :output_commit_failed,
            "artifact destination escapes output_directory: $absolute",
        ),
    )
    return absolute
end

function _runner_ensure_parent!(root::_RunnerDirectoryIdentity, destination::String)
    _runner_require_current_root(root)
    parent = dirname(destination)
    relative = relpath(parent, root.path)
    current = root.path
    relative == "." && return current
    for component in splitpath(relative)
        component == "." && continue
        current = joinpath(current, component)
        observed = _runner_file_stat(current; absent_ok = true)
        if observed === nothing
            try
                mkdir(current)
            catch error
                _runner_file_stat(current; absent_ok = true) === nothing && rethrow(error)
            end
            observed = _runner_file_stat(current)
        end
        isdir(observed) && !islink(observed) || throw(
            RunnerError(
                :output_commit_failed,
                "artifact parent must be a non-symbolic-link directory: $current",
            ),
        )
    end
    _runner_require_current_root(root)
    return parent
end

function _runner_sync_file(stream::IO)
    result = if Sys.iswindows()
        ccall(:_commit, Cint, (Cint,), Base.fd(stream))
    else
        ccall(:fsync, Cint, (Cint,), Base.fd(stream))
    end
    systemerror("artifact file synchronization", result != 0)
    return nothing
end

function _runner_path_matches_identity(path::String, artifact::_RunnerStagedArtifact)
    observed = _runner_file_stat(path; absent_ok = true)
    observed === nothing && return false
    _runner_stat_matches_artifact(observed, artifact) || return false
    digest = try
        open(path, "r") do stream
            opened = stat(stream)
            isfile(opened) &&
            opened.device == artifact.device &&
            opened.inode == artifact.inode || return nothing
            value = bytes2hex(sha256(stream))
            closed = stat(stream)
            opened.device == closed.device &&
            opened.inode == closed.inode &&
            opened.size == closed.size || return nothing
            return value
        end
    catch
        nothing
    end
    digest == artifact.sha256 || return false
    final = _runner_file_stat(path; absent_ok = true)
    return final !== nothing && _runner_stat_matches_artifact(final, artifact)
end

function _runner_authenticate_file(
    path::String,
    artifact::_RunnerStagedArtifact,
    role::String,
)
    _runner_path_matches_identity(path, artifact) || throw(
        RunnerError(
            :output_commit_failed,
            "$role no longer matches its transaction-owned byte identity: $path",
        ),
    )
    return nothing
end

function _runner_remove_verified_path!(
    matcher,
    operations::_AbstractRunnerFileOperations,
    path::String,
)
    try
        observed = _runner_file_stat(path; absent_ok = true)
        observed === nothing && return :absent
        matcher(observed) || return :manual
        _runner_remove_path!(operations, path)
        return _runner_file_stat(path; absent_ok = true) === nothing ? :removed : :manual
    catch
        return :manual
    end
end

function _runner_remove_created_path!(
    operations::_AbstractRunnerFileOperations,
    path::String,
    device::UInt64,
    inode::UInt64,
)
    return _runner_remove_verified_path!(operations, path) do observed
        isfile(observed) &&
            !islink(observed) &&
            observed.device == device &&
            observed.inode == inode
    end
end

function _runner_with_recovery_paths(
    message::String;
    recovered_published_paths = (),
    manual_recovery_paths = (),
)
    recovered = Tuple(String(path) for path in recovered_published_paths)
    manual = Tuple(String(path) for path in manual_recovery_paths)
    isempty(recovered) ||
        (message *= ". Recovered published paths: $(join(recovered, ", "))")
    isempty(manual) ||
        (message *= ". Manual recovery required for paths: $(join(manual, ", "))")
    return message
end

function _runner_stat_matches_artifact(observed, artifact)
    return isfile(observed) &&
           !islink(observed) &&
           observed.device == artifact.device &&
           observed.inode == artifact.inode &&
           observed.size >= 0 &&
           UInt64(observed.size) == artifact.byte_count
end
