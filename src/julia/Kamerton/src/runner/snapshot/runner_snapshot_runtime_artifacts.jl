function _runner_collect_runtime_artifact_owners!(
    owners,
    rows,
    route,
    extension = route === :reactant ?
                Base.get_extension(@__MODULE__, :KamertonReactantExt) : nothing,
)
    if route === :host
        enzyme = Base.get_extension(@__MODULE__, :KamertonEnzymeExt)
        isnothing(enzyme) || push!(owners, enzyme)
    elseif route === :reactant
        extension === nothing &&
            throw(_runner_snapshot_error("the executing Reactant extension is not loaded"))
        push!(owners, extension)
        append!(
            rows,
            Base.@invokelatest(
                extension._reactant_loaded_build_artifacts(
                    _runner_loaded_artifact,
                    _runner_native_error,
                )
            ),
        )
    end
    return nothing
end

# The executing project-owned code per route: the engine package plus its selected extension.
# Third-party packages are identified by the recorded lockfile instead.
const _RUNNER_ABSENT_IMAGE_REASONS = (
    host = "the engine package was compiled from committed source inside this Julia process; " *
           "no persisted package image was loaded",
    reactant = "the engine package or its Reactant extension was compiled from committed source " *
               "inside this Julia process; no complete persisted package image set was loaded",
)

"""Record a fixed project artifact only when its exact path is in the loaded image inventory."""
function _runner_loaded_artifact(relative_path::String, loaded_paths)
    return _runner_snapshot_fact("loaded project runtime artifact") do
        path = joinpath(_runner_repository_root(), relative_path)
        isfile(path) &&
        any(loaded -> isfile(loaded) && realpath(loaded) == realpath(path), loaded_paths) ||
            throw(
                _runner_snapshot_error(
                    "the required project runtime artifact is not loaded",
                ),
            )
        Dict{String,Any}("path" => relative_path, "sha256" => bytes2hex(open(sha256, path)))
    end
end

"""Record the package images actually loaded for the executing project code, or why none were."""
function _runner_build_artifacts(route::Symbol)
    route in (:host, :reactant) ||
        throw(_runner_snapshot_error("unknown runtime evidence route"))
    owners = Module[@__MODULE__]
    rows = Dict{String,Any}[]
    _runner_collect_runtime_artifact_owners!(owners, rows, route)
    absent = Dict{String,Any}(
        "files" => Any[],
        "absence_reason" => getfield(_RUNNER_ABSENT_IMAGE_REASONS, route),
    )
    for owner in owners
        origin = get(Base.pkgorigins, Base.PkgId(owner), nothing)
        cache = origin === nothing ? nothing : origin.cachepath
        if cache === nothing
            # The native shim is still a loaded project artifact when Julia's
            # package/extension was compiled in-process without a persisted image.
            route === :reactant && continue
            return absent
        end
        files = String[cache]
        image = Base.ocachefile_from_cachefile(cache)
        Base.JLOptions().use_pkgimages != 0 && isfile(image) && push!(files, image)
        directory = "compiled/v$(VERSION.major).$(VERSION.minor)/$(nameof(owner))/"
        append!(
            rows,
            _runner_snapshot_fact("loaded package image") do
                [
                    Dict{String,Any}(
                        "path" => directory * basename(file),
                        "sha256" => bytes2hex(open(sha256, file)),
                    ) for file in files
                ]
            end,
        )
    end
    isempty(rows) && return absent
    sort!(rows; by = row -> row["path"])
    return Dict{String,Any}("files" => Any[rows...], "absence_reason" => nothing)
end
