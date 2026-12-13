# Setup may download into a new depot. Verification only reads that depot.
import Pkg
using Base.BinaryPlatforms: HostPlatform

function reactant_cpu_artifact()
    package = Pkg.dependencies()[Base.UUID("0192cb87-2b54-54ad-80e0-3be72ad8a3c0")]
    package.name == "Reactant_jll" && package.is_tracking_registry ||
        error("The Reactant environment must contain the registry-pinned Reactant_jll.")
    bytes2hex(Pkg.GitTools.tree_hash(package.source)) == package.tree_hash ||
        error("The installed Reactant_jll source does not match its manifest.")

    # Select the release build for this host explicitly. The GPU environment's
    # preferences stay untouched, and selecting an artifact runs no GPU code.
    platform = HostPlatform()
    platform["mode"] = "opt"
    platform["gpu"] = "none"
    platform["gpu_version"] = "none"
    catalog = joinpath(package.source, "Artifacts.toml")
    hash = Pkg.Artifacts.artifact_hash("Reactant", catalog; platform)
    isnothing(hash) &&
        error("The pinned Reactant_jll provides no CPU artifact for this host.")
    return (; version = package.version, catalog, platform, hash)
end

function prepare_reactant_cpu_artifact(action, depot)
    action in ("stage", "verify") || error("Expected stage or verify.")
    isabspath(depot) && isdir(depot) || error("Expected an existing absolute depot path.")
    artifact = reactant_cpu_artifact()
    directory = joinpath(realpath(depot), "artifacts")
    islink(directory) && error("The depot's artifacts directory must not be a symlink.")
    Pkg.Artifacts.with_artifacts_directory(directory) do
        expected = joinpath(directory, string(artifact.hash))
        !islink(expected) && Pkg.Artifacts.artifact_path(artifact.hash) == expected ||
            error("The pinned CPU artifact must be present in the selected depot itself.")
        if action == "stage"
            Pkg.Artifacts.ensure_artifact_installed(
                "Reactant",
                artifact.catalog;
                platform = artifact.platform,
            )
        end
        isdir(expected) ||
            error("Missing Reactant CPU artifact $(artifact.hash) in this depot.")
        Pkg.Artifacts.verify_artifact(artifact.hash; honor_overrides = true) || error(
            "Reactant CPU artifact contents differ from the pinned tree $(artifact.hash).",
        )
    end
    println("Reactant_jll $(artifact.version): opt CPU artifact $(artifact.hash) verified")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 ||
        error("Usage: reactant_cpu_artifact.jl stage|verify ABSOLUTE_DEPOT")
    prepare_reactant_cpu_artifact(ARGS...)
end
