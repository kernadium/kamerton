# Existing gate bodies are functions so native source amendment counts their
# executable guards even when the coverage suite does not invoke a quality gate.
import Logging, StyledStrings
using Kamerton

function quality_format()
    JuliaFormatter.format(
        @__DIR__;
        overwrite = false,
        throw_on_error = true,
        verbose = false,
    ) || error("JuliaFormatter found files that require formatting")
end

function quality_lint()
    Aqua.test_all(Kamerton)
    # This existing collector control requires the already-pinned quality depot,
    # not a new runtime dependency in the backend-free package's unit-test entry.
    Base.include(@__MODULE__, joinpath(@__DIR__, "test", "quality_coverage_tests.jl"))
end

"""
Load the packages the selected route analyzes. CPU BLAS needs Enzyme, not Reactant.
The Reactant source-deprecation check also loads the quality tools.
"""
function quality_load_route(route)
    @eval using JET
    route == "reactant_xla" && (@eval using Reactant, Aqua, CoverageTools, JuliaFormatter)
    if route == "cpu_blas" || route == "all"
        Base.include(@__MODULE__, joinpath(@__DIR__, "bin", "cpu_blas_import.jl"))
    end
    return nothing
end

"""The packages and extension one route covers; an extension that did not load fails."""
function quality_route_modules(route)
    route === nothing && return (Kamerton,)
    enzyme_extension = Base.get_extension(Kamerton, :KamertonEnzymeExt)
    enzyme_extension === nothing && error("the actual Enzyme extension did not load")
    if route == "cpu_blas"
        return (Kamerton, enzyme_extension)
    elseif route == "reactant_xla"
        extension = Base.get_extension(Kamerton, :KamertonReactantExt)
        extension === nothing && error("the actual Reactant extension did not load")
        println("Reactant ", Base.pkgversion(Reactant), " ", pathof(Reactant))
        return (Kamerton, enzyme_extension, extension)
    end
    error("unknown Julia quality route: $route")
end

"""
The definition-time deprecation check: quality_load_route loaded every package
of the route from source, so a deprecated definition has already failed this process
(--depwarn=error, or the Reactant guard's exit check). Package images would skip the
definitions, so this row refuses them. JET runs in the route's typecheck row, from images.
"""
function quality_deprecations(route)
    Base.JLOptions().use_compiled_modules == 0 ||
        error("the deprecation check must load every package from source")
    for component in quality_route_modules(route)
        println("DEPRECATIONS_COMPONENT ", nameof(component), " ", pathof(component))
    end
end

function quality_typecheck(route; run_census_control::Bool = true)
    if route == "all"
        Base.get_extension(Kamerton, :KamertonReactantExt) === nothing &&
        !any(key -> key.name == "Reactant", keys(Base.loaded_modules)) ||
            error("cpu_blas typecheck must execute before Reactant loads")
        quality_typecheck("cpu_blas"; run_census_control = true)
        quality_load_route("reactant_xla")
        return Base.invokelatest(
            quality_typecheck,
            "reactant_xla";
            run_census_control = false,
        )
    end
    modules = quality_route_modules(route)
    println("Julia ", VERSION, "; JET ", Base.pkgversion(JET), " ", pathof(JET))
    # Negative control for the typed port fallbacks this route's analysis needs: JET must
    # still report a port call with the wrong request type. A failure fails this gate.
    route == "cpu_blas" &&
        Base.include(@__MODULE__, joinpath(@__DIR__, "test", "quality_typecheck_tests.jl"))
    # Negative control for the census guard below: an analysis of no definitions must fail.
    run_census_control && Base.include(
        @__MODULE__,
        joinpath(@__DIR__, "test", "quality_typecheck_census_tests.jl"),
    )
    reports = Any[]
    for component in modules
        println("TYPECHECK_COMPONENT ", nameof(component), " ", pathof(component))
        report = quality_typecheck_component(component, modules)
        show(stdout, MIME("text/plain"), report)
        append!(reports, JET.get_reports(report))
    end
    isempty(reports) || error("JET package/extension analysis reported errors")
end

"""
JET's package analysis of one component, refused when it analyzed none of its definitions.
JET finds definitions through Revise, which cannot find the files of a package loaded without
a package image before it; JET then prints "No errors detected" for an analysis of nothing,
as the from-source typecheck rows did.
"""
function quality_typecheck_component(component, modules)
    census = IOBuffer()
    report =
        JET.report_package(component; target_modules = modules, toplevel_logger = census)
    quality_typecheck_census(nameof(component), String(take!(census)))
    return report
end

"""Read JET's analysis census for one component; a missing census or no analysis fails."""
function quality_typecheck_census(component_name, census)
    counts = match(
        r"Analyzed all top-level definitions \(all: (\d+) \| analyzed: (\d+) \| cached: (\d+)",
        census,
    )
    counts === nothing && error("JET printed no analysis census for $component_name")
    total, analyzed, cached = parse.(Int, counts.captures)
    println("TYPECHECK_CENSUS $component_name all=$total analyzed=$analyzed cached=$cached")
    analyzed + cached > 0 ||
        error("JET analyzed none of the definitions of $component_name")
    return (; total, analyzed, cached)
end

# Every environment a family's later rows load, relative to this file. The
# build is each family's first gate, so its rows after it load these packages from the
# precompiled caches (--compiled-modules=existing) instead of from source.
const QUALITY_PRECOMPILED_ENVIRONMENTS =
    (".", "environments/reactant", "environments/quality")

function quality_precompile()
    for environment in QUALITY_PRECOMPILED_ENVIRONMENTS
        project = normpath(joinpath(@__DIR__, environment))
        # Only these precompile workers run with --depwarn=no. Reactant 0.2.312's vendored
        # Enzyme.jl defines one Vararg-in-UnionAll method, and --depwarn=error turns that
        # definition into a precompile failure. Definition-time deprecations are judged by
        # the run's from-source deprecation processes (reactant_deprecation_guard.jl for the
        # Reactant packages); every process that loads these caches keeps --depwarn=error,
        # so a deprecated call still fails at run time.
        script = "using Pkg; Pkg.precompile(; strict = true)"
        command = `$(Base.julia_cmd()) --compiled-modules=yes --depwarn=no --project=$project -e $script`
        run(addenv(command, "JULIA_LOAD_PATH" => "@:@stdlib"))
    end
end

"""
Precompile the Reactant environment again for the graphics-card route, into that route's own
compile depot (named by KAMERTON_JULIA_ROCM_DEPOT_PATH). Reactant_jll fixes its library build
(CPU-only or ROCm) when it is precompiled, from REACTANT_GPU at that moment, so this runs with
the graphics-card route's environment: no REACTANT_GPU or REACTANT_GPU_VERSION, as the coverage
child that runs that route strips every REACTANT_* setting.
"""
function quality_precompile_graphics_card_route()
    depots = get(ENV, "KAMERTON_JULIA_ROCM_DEPOT_PATH", "")
    isempty(depots) &&
        error("KAMERTON_JULIA_ROCM_DEPOT_PATH must name the graphics-card route's depots")
    project = normpath(joinpath(@__DIR__, "environments", "reactant"))
    script = "using Pkg; Pkg.precompile(; strict = true)"
    command = `$(Base.julia_cmd()) --compiled-modules=yes --depwarn=no --project=$project -e $script`
    environment = Dict(
        name => value for (name, value) in ENV if !(
            name in
            ("REACTANT_GPU", "REACTANT_GPU_VERSION", "KAMERTON_JULIA_ROCM_DEPOT_PATH")
        )
    )
    environment["JULIA_DEPOT_PATH"] = depots
    environment["JULIA_LOAD_PATH"] = "@:@stdlib"
    run(setenv(command, environment))
end

function quality_build()
    # This source-owned declaration is an actual configured build input.
    Kamerton._runner_consumed_versions()
    @sync begin
        @async quality_precompile()
        @async quality_precompile_graphics_card_route()
    end
    return quality_install_launcher("julia")
end

function quality_build_cpu()
    # Standalone CPU build: precompile CPU environments and install the launcher without ROCm.
    Kamerton._runner_consumed_versions()
    quality_precompile()
    return quality_install_launcher("julia")
end

function quality_install_launcher(engine)
    entry_directory = normpath(joinpath(@__DIR__, "..", "..", "..", "build", "bin"))
    islink(entry_directory) && error("named Julia entry directory is a symlink")
    mkpath(entry_directory)
    entry = joinpath(entry_directory, "kamerton-engine-" * engine)
    (islink(entry) || (ispath(entry) && !isfile(entry))) &&
        error("named Julia entry is not a regular generated file")
    template = joinpath(@__DIR__, "bin", "kamerton-engine-" * engine * ".in")
    islink(template) && error("named Julia entry template is a symlink")
    write(entry, read(template))
    chmod(entry, 0o755)
    println("JULIA_NAMED_EXECUTABLE ", entry)
end

function quality_arguments(arguments)
    length(arguments) in (1, 2) ||
        error("quality.jl expects a gate and optional typecheck route")
    gate = arguments[1]
    route = length(arguments) == 2 ? arguments[2] : nothing
    if route !== nothing
        (gate == "typecheck" && route in ("cpu_blas", "reactant_xla", "all")) ||
            (gate == "deprecations" && route == "reactant_xla") ||
            error("unsupported Julia quality gate and route: $gate, $route")
    end
    return gate, route
end

function quality_dispatch(gate, route)
    if gate == "format"
        @eval using JuliaFormatter
        return Base.invokelatest(quality_format)
    elseif gate == "lint"
        @eval using Aqua
        return Base.invokelatest(quality_lint)
    elseif gate == "typecheck"
        quality_load_route(route)
        return Base.invokelatest(quality_typecheck, route)
    elseif gate == "deprecations"
        quality_load_route(route)
        return Base.invokelatest(quality_deprecations, route)
    elseif gate == "build"
        return Base.invokelatest(quality_build)
    elseif gate == "build-cpu"
        return Base.invokelatest(quality_build_cpu)
    end
    error("unknown Julia quality gate: $gate")
end

function quality_main(arguments)
    VERSION == v"1.13.4" || error("quality.jl requires Julia 1.13.4")
    gate, route = quality_arguments(arguments)
    return quality_dispatch(gate, route)
end

if (@__MODULE__) === Main && abspath(PROGRAM_FILE) == @__FILE__
    quality_main(ARGS)
end
