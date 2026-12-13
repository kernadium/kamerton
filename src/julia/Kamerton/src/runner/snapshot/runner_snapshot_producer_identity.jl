function _runner_validate_producer_artifact_inventories(producer, paths)
    for name in ("dependency_locks", "build_artifacts")
        inventory = _runner_closed_object(producer[name], ("files", "absence_reason"), name)
        files = _runner_array(inventory["files"], "$name files")
        file_paths = String[]
        for row in files
            entry = _runner_closed_object(row, ("path", "sha256"), "$name file")
            push!(file_paths, _runner_string(entry["path"], "$name path"))
            _runner_sha256(entry["sha256"], "$name digest")
        end
        paths(file_paths) || throw(
            ConfigurationError("producer file paths are not sorted unique relative paths"),
        )
        if isempty(files)
            _runner_string(inventory["absence_reason"], "$name absence")
        else
            inventory["absence_reason"] === nothing ||
                throw(ConfigurationError("retained files also claim absence"))
        end
    end
    return nothing
end

function _runner_validate_snapshot_source_identity(producer)
    implementation = _runner_closed_object(
        producer["implementation"],
        ("projection_id", "family_id", "engine_id", "registered"),
        "snapshot implementation",
    )
    foreach(
        name -> _runner_string(implementation[name], name),
        ("projection_id", "family_id"),
    )
    implementation["registered"] isa Bool ||
        throw(ConfigurationError("producer registered is not boolean"))
    if implementation["registered"]
        _runner_string(implementation["engine_id"], "producer engine")
    else
        implementation["engine_id"] === nothing ||
            throw(ConfigurationError("unregistered producer claims an engine"))
    end
    source = _runner_closed_object(
        producer["source"],
        ("commit", "tree", "roots"),
        "snapshot source",
    )
    source["tree"] isa String &&
    _runner_git_identity(source["tree"]) &&
    _runner_optional_git_identity(source["commit"]) || throw(
        ConfigurationError("producer source tree or optional public commit is invalid"),
    )
    roots = _runner_array(source["roots"], "producer roots")
    paths(rows) =
        all(
            path ->
                path isa String &&
                !isempty(path) &&
                !isabspath(path) &&
                !occursin('\\', path) &&
                all(part -> !(part in ("", ".", "..")), split(path, '/')),
            rows,
        ) &&
        issorted(rows) &&
        allunique(rows)
    !isempty(roots) && paths(roots) || throw(
        ConfigurationError("producer source roots are not sorted unique relative paths"),
    )
    return paths
end

"""Both shipping backends belong to the registered Julia engine."""
function _runner_producer_family(route::Symbol)
    route in (:host, :reactant) ||
        throw(_runner_snapshot_error("unknown runtime evidence route"))
    return _RUNNER_BACKWARD_FAMILY_ID
end

function _runner_producer_identity(
    family_id::String,
    route::Symbol,
    source,
    dependency_locks,
    runtime_toolchain = (),
)
    entries =
        Dict{String,Any}[Dict{String,Any}("name" => "julia", "version" => string(VERSION))]
    for (name, version) in runtime_toolchain
        name isa String && version isa String && !isempty(name) && !isempty(version) ||
            throw(
                _runner_snapshot_error(
                    "runtime toolchain entries must be nonempty names and versions",
                ),
            )
        push!(entries, Dict{String,Any}("name" => name, "version" => version))
    end
    sort!(entries; by = entry -> entry["name"])
    allunique(entry["name"] for entry in entries) ||
        throw(_runner_snapshot_error("runtime toolchain names must be unique"))
    family_id == _runner_producer_family(route) ||
        throw(_runner_snapshot_error("producer family differs from route family"))
    return Dict{String,Any}(
        "implementation" => Dict{String,Any}(
            "projection_id" => "julia",
            "family_id" => family_id,
            "engine_id" => "julia",
            "registered" => true,
        ),
        "source" => Dict{String,Any}(
            "commit" => source.commit,
            "tree" => source.tree,
            "roots" => Any[_RUNNER_SOURCE_ROOT],
        ),
        "toolchain" => Any[entries...],
        "dependency_locks" => dependency_locks,
        "build_artifacts" => _runner_build_artifacts(route),
    )
end

"""Validate the existing inline producer grammar without inventing a current-runtime observation."""
function _runner_validate_snapshot_producer(value)
    try
        producer = _runner_closed_object(
            value,
            (
                "implementation",
                "source",
                "toolchain",
                "dependency_locks",
                "build_artifacts",
            ),
            "snapshot producer",
        )
        paths = _runner_validate_snapshot_source_identity(producer)
        toolchain = _runner_array(producer["toolchain"], "producer toolchain")
        names = String[]
        for row in toolchain
            entry =
                _runner_closed_object(row, ("name", "version"), "producer toolchain entry")
            push!(names, _runner_string(entry["name"], "toolchain name"))
            _runner_string(entry["version"], "toolchain version")
        end
        !isempty(names) && issorted(names) && allunique(names) || throw(
            ConfigurationError("producer toolchain is not sorted, unique and nonempty"),
        )
        _runner_validate_producer_artifact_inventories(producer, paths)
        return value
    catch error
        error isa Union{RunnerError,ConfigurationError} || rethrow()
        throw(
            _runner_producer_malformed(
                "invalid snapshot producer: " * sprint(showerror, error),
            ),
        )
    end
end
