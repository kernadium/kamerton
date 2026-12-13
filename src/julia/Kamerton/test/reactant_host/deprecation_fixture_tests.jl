# Negative fixtures. The registered Julia rows load precompiled packages with
# --depwarn=error, except the from-source deprecation rows: a definition-time deprecation is
# printed only when source is evaluated. Each kind must fail in the process meant to catch it.
const DEPRECATION_FIXTURE_ENVIRONMENT =
    normpath(joinpath(@__DIR__, "..", "..", "environments", "reactant"))
const DEPRECATION_FIXTURE_GUARD =
    normpath(joinpath(@__DIR__, "..", "..", "reactant_deprecation_guard.jl"))

"""Run one CPU-only Reactant child with exact load options; return its exit code and stderr."""
function deprecation_fixture_child(options::Vector{String}, script::String)
    julia = first(Base.julia_cmd().exec)
    command = `$julia --startup-file=no --history-file=no --threads=1 $options
        --project=$DEPRECATION_FIXTURE_ENVIRONMENT -e $script`
    command = addenv(
        command,
        "JULIA_LOAD_PATH" => "@:@stdlib",
        "REACTANT_GPU" => "none",
        "REACTANT_GPU_VERSION" => "none",
    )
    errors = IOBuffer()
    process = run(pipeline(ignorestatus(command); stdout = devnull, stderr = errors))
    return (; exit_code = process.exitcode, errors = String(take!(errors)))
end

const DEPRECATION_FIXTURE_FROM_SOURCE_RESULTS = let
    options = ["--depwarn=yes", "--compiled-modules=no", "-L", DEPRECATION_FIXTURE_GUARD]
    cases = (
        ("clean-control", ""),
        ("planted-definition", "planted(values::Tuple{Vararg{<:Integer}}) = values; "),
    )
    tasks = [
        (
            id,
            @async deprecation_fixture_child(
                options,
                "using Kamerton; " * planted * "nothing",
            )
        ) for (id, planted) in cases
    ]
    Dict(id => fetch(task) for (id, task) in tasks)
end

@testset "Should fail the from-source guard process when a definition wraps Vararg in a UnionAll [$id]" for (
    id,
    planted,
) in (
    ("clean-control", ""),
    ("planted-definition", "planted(values::Tuple{Vararg{<:Integer}}) = values; "),
)
    # Given: the Reactant deprecation row's from-source load options under the guard
    # When: our own code is loaded after the vendor boundary, with or without the planted method
    observed = DEPRECATION_FIXTURE_FROM_SOURCE_RESULTS[id]
    # Then: only the planted definition-time deprecation fails the guarded process
    if isempty(planted)
        @test observed.exit_code == 0
        @test occursin("REACTANT_LOAD_GUARD valid=true", observed.errors)
    else
        @test observed.exit_code != 0
        @test occursin("REACTANT_LOAD_GUARD valid=false", observed.errors)
        @test occursin(
            "Wrapping `Vararg` directly in UnionAll is deprecated",
            observed.errors,
        )
    end
end

@testset "Should fail a precompiled-package process when it calls a deprecated function [$id]" for (
    id,
    planted,
) in (
    ("clean-control", ""),
    ("planted-call", "one(CartesianIndex(1, 1)); "),
)
    # Given: the ordinary rows' load options; exit 9 marks a Reactant not loaded from its cache
    options = ["--depwarn=error", "--compiled-modules=existing"]
    script =
        "using Reactant, Kamerton; " *
        "Base.pkgorigins[Base.PkgId(Reactant)].cachepath === nothing && exit(9); " *
        planted *
        "nothing"
    # When: the child runs with or without one deprecated Base call at run time
    observed = deprecation_fixture_child(options, script)
    # Then: the precompiled caches load, and only the planted call fails the process
    if isempty(planted)
        @test observed.exit_code == 0
    else
        @test observed.exit_code == 1
        @test occursin("`one(i::CartesianIndex)` is deprecated", observed.errors)
    end
end
