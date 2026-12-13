"""PROTOCOL-001 `gradient_snapshot_v1` provenance for the ordinary host backward producer."""

# Contract: orchestration-supplied source identity, the same variables the Rust educational
# producer reads. The runtime never derives commit or tree from Git or from the checkout.
const _RUNNER_SOURCE_COMMIT_VARIABLE = "KAMERTON_SOURCE_COMMIT"
const _RUNNER_SOURCE_TREE_VARIABLE = "KAMERTON_SOURCE_TREE"
# The launcher selects one pinned project for OpenBLAS and Reactant execution.
const _RUNNER_SOURCE_ROOT = "src/julia/Kamerton"
const _RUNNER_EXECUTION_MANIFEST = "$_RUNNER_SOURCE_ROOT/environments/reactant/Manifest.toml"

_runner_repository_root() = normpath(joinpath(@__DIR__, "../../../../../.."))

_runner_snapshot_error(message::String) = RunnerError(:snapshot_binding_failed, message)

"""Run one snapshot fact reader; local file-system faults are producer failures, not input artifacts."""
function _runner_snapshot_fact(reader, role::String)
    try
        return reader()
    catch error
        error isa Union{
            SystemError,
            Base.IOError,
            ConfigurationError,
            TensorPackFormatError,
            TensorPackResourceError,
        } || rethrow()
        throw(
            _runner_snapshot_error(
                "$role is unreadable or malformed: $(sprint(showerror, error))",
            ),
        )
    end
end

_runner_git_identity(value::String) =
    occursin(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})\z", value) && any(!=('0'), value)

_runner_optional_git_identity(value) =
    value === nothing || (value isa String && _runner_git_identity(value))

function _runner_source_context()
    public_commit = get(ENV, _RUNNER_SOURCE_COMMIT_VARIABLE, "")
    commit = isempty(public_commit) ? nothing : public_commit
    tree = get(ENV, _RUNNER_SOURCE_TREE_VARIABLE, "")
    _runner_optional_git_identity(commit) && _runner_git_identity(tree) || throw(
        _runner_snapshot_error(
            "snapshot requires a consumed source tree and optional public commit claim",
        ),
    )
    return (; commit, tree)
end

"""Record the committed lockfile of the environment actually active for this route."""
function _runner_dependency_locks(route::Symbol)
    route in (:host, :reactant) ||
        throw(_runner_snapshot_error("unknown runtime evidence route"))
    declared = joinpath(_runner_repository_root(), _RUNNER_EXECUTION_MANIFEST)
    digest = _runner_snapshot_fact("engine dependency lock") do
        active = Base.active_manifest()
        active === nothing &&
            throw(_runner_snapshot_error("no dependency lock is active"))
        isfile(declared) && isfile(active) && realpath(active) == realpath(declared) ||
            throw(
                _runner_snapshot_error(
                    route === :reactant ?
                    "the Reactant route requires its declared environment environments/reactant" :
                    "the OpenBLAS route requires its declared environment environments/reactant",
                ),
            )
        bytes2hex(open(sha256, declared))
    end
    return Dict{String,Any}(
        "files" =>
            Any[Dict{String,Any}("path" => _RUNNER_EXECUTION_MANIFEST, "sha256" => digest)],
        "absence_reason" => nothing,
    )
end
