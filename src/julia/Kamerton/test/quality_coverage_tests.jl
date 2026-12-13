using CoverageTools
using Kamerton
using Test

@testset "Should refuse substituted source entries when native coverage validates its denominator" begin
    # Given: the actual collector validation function with isolated source roots.
    mktempdir() do directory
        source = mkpath(joinpath(directory, "source"))
        path = joinpath(source, "owned.jl")
        write(path, "owned(value) = value + 1\n")
        fixture = Module(gensym(:NativeCoverageSourcesFixture))
        Core.eval(fixture, :(const COVERAGE_SOURCE_ROOTS = ($source,)))
        Core.eval(fixture, :(const COVERAGE_TEST_ROOTS = ()))
        Base.include(
            expression ->
                expression isa Expr &&
                expression.head === :function &&
                expression.args[1] == :(validate_native_cov_sources()) ? expression :
                :(nothing),
            fixture,
            joinpath(@__DIR__, "..", "native_lcov.jl"),
        )
        validate = Base.invokelatest(getfield, fixture, :validate_native_cov_sources)
        # When: a valid root is followed by a linked source substitute.
        @test Base.invokelatest(validate) === nothing
        symlink(path, joinpath(source, "substitute.jl"))
        failure = try
            Base.invokelatest(validate)
        catch error
            error
        end
        # Then: removal of coverage-history storage leaves source safety enforced.
        @test failure isa ErrorException
        @test occursin("source entry is a symlink", failure.msg)
        @test occursin("non-waivable", failure.msg)
    end
end

function native_coverage_lifecycle_fixture(source, path)
    fixture = Module(gensym(:NativeCoverageLifecycleFixture))
    Core.eval(fixture, :(using CoverageTools))
    Core.eval(fixture, :(const COVERAGE_SOURCE_ROOTS = ($source,)))
    Core.eval(fixture, :(const COVERAGE_TEST_ROOTS = ()))
    Core.eval(fixture, :(const COVERAGE_ENTRY_FILES = ($path,)))
    functions = Set((
        :validate_native_cov_sources,
        :native_cov_source_raw,
        :native_cov_raw_metadata,
        :native_cov_raw_files,
        :clean_native_cov_raw,
        :publish_native_lcov,
    ))
    Base.include(
        expression ->
            expression isa Expr &&
            expression.head === :function &&
            expression.args[1].args[1] in functions ? expression : :(nothing),
        fixture,
        joinpath(@__DIR__, "..", "native_lcov.jl"),
    )
    return fixture
end

@testset "Should clean only exact raw counters when native LCOV publication succeeds" begin
    # Given: actual lifecycle functions and a temporary owned source/counter pair.
    mktempdir() do directory
        source = mkpath(joinpath(directory, "source"))
        path = joinpath(source, "owned.jl")
        raw = path * ".123.cov"
        write(path, "owned(value) = value + 1\n")
        write(raw, "        1 owned(value) = value + 1\n")
        unrelated = joinpath(source, "diagnostic.txt")
        write(unrelated, "keep diagnostic")
        orphan = joinpath(source, "unrelated.jl.99.cov")
        write(orphan, "unknown source output must remain\n")
        lookalike = path * ".unrelated.jl.99.cov"
        fixture = native_coverage_lifecycle_fixture(source, path)
        discover = Base.invokelatest(getfield, fixture, :native_cov_raw_files)
        clean = Base.invokelatest(getfield, fixture, :clean_native_cov_raw)
        publish = Base.invokelatest(getfield, fixture, :publish_native_lcov)
        raw_files = Base.invokelatest(discover)
        @test Set(keys(raw_files)) == Set((raw,))
        files = CoverageTools.process_folder(source)
        @test only(files).coverage == [1]
        output = joinpath(directory, "coverage.info")
        # When: the supplier's substring matcher would also consume a foreign counter.
        write(lookalike, "     1000 owned(value) = value + 1\n")
        @test_throws ErrorException "ambiguous native coverage counter" Base.invokelatest(
            discover,
        )
        @test_throws ErrorException "ambiguous native coverage counter" Base.invokelatest(
            publish,
            output,
            files,
            raw_files,
        )
        @test !ispath(output)
        @test read(raw, String) == "        1 owned(value) = value + 1\n"
        @test read(lookalike, String) == "     1000 owned(value) = value + 1\n"
        @test read(orphan, String) == "unknown source output must remain\n"
        rm(lookalike) # Remove only this test-created contamination fixture.
        # A publication failure before LCOV exists leaves counters diagnosable.
        @test_throws SystemError Base.invokelatest(
            publish,
            joinpath(directory, "missing", "coverage.info"),
            files,
            raw_files,
        )
        @test isfile(raw)
        write(raw, read(raw, String) * "        - changed counter\n")
        @test_throws ErrorException "raw counters changed" Base.invokelatest(
            clean,
            raw_files,
        )
        @test isfile(raw)
        # Then: successful publication cleans only the exact validated raw targets.
        Base.invokelatest(publish, output, files, Base.invokelatest(discover))
        @test !ispath(raw)
        @test isfile(output)
        @test only(CoverageTools.LCOV.readfile(output)).coverage == [1]
        @test read(path, String) == "owned(value) = value + 1\n"
        @test read(unrelated, String) == "keep diagnostic"
        @test read(orphan, String) == "unknown source output must remain\n"
        symlink(unrelated, raw)
        @test_throws ErrorException "source entry is a symlink" Base.invokelatest(discover)
        @test isfile(unrelated)
    end
end

@testset "Should count quality guards when native source amendment inspects the gate entry" begin
    # Given: the actual function-bodied gate entry and the pinned source-amended collector
    path = joinpath(@__DIR__, "..", "quality.jl")
    source_lines = readlines(path)
    guard_line = findfirst(line -> occursin("VERSION ==", line), source_lines)
    fixture = Module(gensym(:QualityGateFixture))
    Base.include(fixture, path)
    @test !isdefined(fixture, :Aqua)
    # When: existing CoverageTools processes the source without executing a quality suite
    observed = CoverageTools.process_file(path)
    total = last(CoverageTools.get_summary(observed))
    # Then: executable guards remain reportable and retain their original refusal behavior
    @test total > 0
    @test guard_line !== nothing
    @test observed.coverage[guard_line] !== nothing
    @test_throws ErrorException "expects a gate" Base.invokelatest(
        getfield(fixture, :quality_main),
        String[],
    )
    @test_throws ErrorException "unsupported Julia quality gate and route" Base.invokelatest(
        getfield(fixture, :quality_main),
        ["format", "reactant_xla"],
    )
    @test_throws ErrorException "unknown Julia quality gate" Base.invokelatest(
        getfield(fixture, :quality_main),
        ["unknown"],
    )
end

@testset "Should validate before dispatch when quality gate arguments are supplied" begin
    # Given: the actual entry without loading any gate-specific dependency
    fixture = Module(gensym(:QualityArgumentsFixture))
    Base.include(fixture, joinpath(@__DIR__, "..", "quality.jl"))
    validate = getfield(fixture, :quality_arguments)
    main = getfield(fixture, :quality_main)
    # When: valid arguments are parsed without activating their gates
    for gate in ("format", "lint", "typecheck", "build", "unknown")
        # Then: unknown gate rejection remains dispatch-owned, after route validation
        @test Base.invokelatest(validate, [gate]) == (gate, nothing)
    end
    @test Base.invokelatest(validate, ["typecheck", "reactant_xla"]) ==
          ("typecheck", "reactant_xla")
    for (gate, route) in (("typecheck", "cpu_blas"), ("deprecations", "reactant_xla"))
        @test Base.invokelatest(validate, [gate, route]) == (gate, route)
    end
    @testset "Should retain exact errors when quality arguments are invalid [$id]" for (
        id,
        arguments,
        message,
    ) in (
        ("empty", String[], "quality.jl expects a gate and optional typecheck route"),
        (
            "extra",
            ["format", "bad", "extra"],
            "quality.jl expects a gate and optional typecheck route",
        ),
        (
            "format-route",
            ["format", "reactant_xla"],
            "unsupported Julia quality gate and route: format, reactant_xla",
        ),
        (
            "unknown-route-first",
            ["unknown", "bad"],
            "unsupported Julia quality gate and route: unknown, bad",
        ),
        (
            "typecheck-route",
            ["typecheck", "bad"],
            "unsupported Julia quality gate and route: typecheck, bad",
        ),
        ("unknown", ["unknown"], "unknown Julia quality gate: unknown"),
    )
        # Given: one invalid argument row and its original exact error
        # When: the actual entry validates before dispatch
        observed = try
            Base.invokelatest(main, arguments)
        catch error
            error
        end
        # Then: the same exception and error ordering are retained
        @test observed isa ErrorException
        @test observed.msg == message
    end
    @test !any(
        name -> Base.invokelatest(isdefined, fixture, name),
        (:JuliaFormatter, :Aqua, :JET, :Enzyme, :Reactant, :Pkg),
    )
end

@testset "Should invoke the fresh gate body when lazy quality dispatch imports its dependency" begin
    # Given: the real entry and a test-local gate body, not a whole formatter execution
    fixture = Module(gensym(:QualityDispatchFixture))
    Base.include(fixture, joinpath(@__DIR__, "..", "quality.jl"))
    @test !isdefined(fixture, :JuliaFormatter)
    Core.eval(
        fixture,
        quote
            function invoke_fresh_quality_dispatch()
                Core.eval(@__MODULE__, :(quality_format() = :fresh_format_body))
                return quality_main(["format"])
            end
        end,
    )
    # When: normal main/dispatch uses the existing lazy import and invokelatest seam
    observed = Base.invokelatest(getfield(fixture, :invoke_fresh_quality_dispatch))
    # Then: the latest body returns unchanged without running a whole quality suite
    @test observed === :fresh_format_body
    @test Base.invokelatest(isdefined, fixture, :JuliaFormatter)
    @test !any(
        name -> Base.invokelatest(isdefined, fixture, name),
        (:Aqua, :JET, :Enzyme, :Reactant, :Pkg),
    )
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should retain source omissions when only one function is called [quality-coverage-census]" begin
    # Given: two owned files and an executed vendor file outside the tracked root.
    mktempdir() do directory
        owned = mkpath(joinpath(directory, "src", "julia"))
        vendor_directory = mkpath(joinpath(directory, "vendor"))
        executed = joinpath(owned, "executed.jl")
        omitted = joinpath(owned, "omitted.jl")
        vendor = joinpath(vendor_directory, "vendor.jl")
        vendor_source = "function vendor_called(input_value)\n    input_value + 2\nend\n"
        write(
            executed,
            "module CoverageFixture\nfunction called(input_value)\n    input_value + 1\nend\nfunction uncalled(input_value)\n    input_value - 1\nend\nend\n",
        )
        write(omitted, "function omitted(input_value)\n    input_value * 2\nend\n")
        write(vendor, vendor_source)
        script =
            "include(" *
            repr(executed) *
            "); @assert CoverageFixture.called(1) == 2; " *
            "include(" *
            repr(vendor) *
            "); @assert vendor_called(1) == 3"
        # When: the native collector executes only the called method in the first file.
        run(
            `$(Base.julia_cmd()) --startup-file=no --history-file=no --code-coverage=@$owned -e $script`,
        )
        raw = CoverageTools.process_cov(executed, owned)
        @test raw[3] > 0
        @test raw[6] === nothing
        @test isempty(
            filter(
                name -> startswith(name, "omitted.jl.") && endswith(name, ".cov"),
                readdir(owned),
            ),
        )
        # Then: vendor bytes stay untouched/untracked; owned omissions stay uncovered.
        @test readdir(vendor_directory) == ["vendor.jl"]
        @test read(vendor, String) == vendor_source
        @test get(ENV, "DISABLE_AMEND_COVERAGE_FROM_SRC", "no") == "no"
        files = CoverageTools.process_folder(owned)
        @test Set(basename(file.filename) for file in files) ==
              Set(("executed.jl", "omitted.jl"))
        observed = only(file for file in files if basename(file.filename) == "executed.jl")
        absent = only(file for file in files if basename(file.filename) == "omitted.jl")
        @test observed.coverage[3] > 0
        @test observed.coverage[6] == 0
        @test absent.coverage[2] == 0
        @test first(CoverageTools.get_summary(absent)) == 0
        output = joinpath(directory, "merged.info")
        CoverageTools.LCOV.writefile(output, files)
        restored = CoverageTools.LCOV.readfile(output)
        @test CoverageTools.get_summary(restored) == CoverageTools.get_summary(files)
    end
end

"""Enumerate the Julia paths required by COV-001 without reading the collector's inventory."""
function declared_julia_coverage_inventory(repository)
    decision_file = joinpath(repository, "spec", "decisions", "COV-001.json")
    decision = Kamerton._parse_json(read(decision_file))
    denominator = Dict(Dict(decision.members)["denominator"].members)
    julia = Dict(denominator["julia"].members)
    isempty(julia["production_roots"]) && error("no declared Julia production roots")
    isempty(julia["production_support_files"]) && error("no declared Julia entry files")
    paths = String[]
    for relative_root in julia["production_roots"]
        append_owned_coverage_root!(paths, joinpath(repository, relative_root))
    end
    for relative_file in julia["production_support_files"]
        path = joinpath(repository, relative_file)
        endswith(path, ".jl") && isfile(path) && !islink(path) ||
            error("invalid declared Julia entry: $path")
        push!(paths, path)
    end
    return (;
        paths,
        roots = julia["production_roots"],
        entries = julia["production_support_files"],
    )
end

function append_owned_coverage_root!(paths, root)
    isdir(root) && !islink(root) || error("invalid declared coverage root: $root")
    prior = length(paths)
    for (directory, children, files) in walkdir(root; follow_symlinks = false)
        any(name -> islink(joinpath(directory, name)), children) &&
            error("linked coverage directory under $directory")
        append_owned_coverage_sources!(paths, directory, files)
    end
    length(paths) > prior || error("empty declared coverage root: $root")
end

function append_owned_coverage_sources!(paths, directory, files)
    for name in files
        endswith(name, ".jl") || continue
        path = joinpath(directory, name)
        isfile(path) && !islink(path) || error("invalid owned Julia source: $path")
        push!(paths, path)
    end
end

function require_exact_coverage_inventory(expected, observed)
    isempty(expected) && error("empty declared coverage inventory")
    isempty(observed) && error("empty collected coverage inventory")
    allunique(expected) || error("duplicate declared coverage path")
    allunique(observed) || error("duplicate collected coverage path")
    missing, extra = setdiff(expected, observed), setdiff(observed, expected)
    isempty(missing) && isempty(extra) ||
        error("coverage inventory mismatch: missing=$missing; extra=$extra")
    return nothing
end

@testset "Should reject missing, extra and repeated files when comparing coverage inventories" begin
    # Given: two required files and several faulty selections, including an equal-sized substitution.
    expected = ["first.jl", "second.jl"]
    # When: the same check used on the real collector compares these inventories.
    # Then: ordering is immaterial, but neither an empty inventory nor a substituted file is valid.
    @test require_exact_coverage_inventory(expected, reverse(expected)) === nothing
    for (declared, collected, message) in (
        (expected, ["first.jl"], "coverage inventory mismatch"),
        (expected, [expected..., "extra.jl"], "coverage inventory mismatch"),
        (expected, ["first.jl", "extra.jl"], "coverage inventory mismatch"),
        (expected, [expected..., first(expected)], "duplicate collected"),
        ([expected..., first(expected)], expected, "duplicate declared"),
        (expected, String[], "empty collected"),
        (String[], String[], "empty declared"),
    )
        @test_throws ErrorException message require_exact_coverage_inventory(
            declared,
            collected,
        )
    end
end

@testset "Should parse every owned production source when pinned CoverageTools amends line coverage" begin
    # Given: the machine-readable COV-001 denominator and the real native collection function.
    repository = normpath(joinpath(@__DIR__, "..", "..", "..", ".."))
    declaration = declared_julia_coverage_inventory(repository)
    census = Module(gensym(:NativeCoverageCensusFixture))
    Core.eval(census, :(using CoverageTools))
    constants = (:COVERAGE_SOURCE_ROOTS, :COVERAGE_ENTRY_FILES)
    Base.include(census, joinpath(@__DIR__, "..", "native_lcov.jl")) do expression
        expression isa Expr && expression.head in (:const, :function) || return :(nothing)
        signature = first(expression.args)
        signature isa Expr || return :(nothing)
        if expression.head === :const &&
           signature.head === :(=) &&
           first(signature.args) in constants
            return expression
        end
        if expression.head === :function && signature == :(native_coverage_records())
            return expression
        end
        return :(nothing)
    end
    # Check which roots and entries were configured, not just the files they happen to contain.
    roots = getfield(census, :COVERAGE_SOURCE_ROOTS)
    entries = getfield(census, :COVERAGE_ENTRY_FILES)
    @test sort([relpath(root, repository) for root in roots]) == sort(declaration.roots)
    @test sort([relpath(file, repository) for file in entries]) == sort(declaration.entries)
    # When: the production collector calls the pinned parser on every selected source.
    @test Base.pkgversion(CoverageTools) == v"1.4.2"
    @test get(ENV, "DISABLE_AMEND_COVERAGE_FROM_SRC", "no") == "no"
    records = Base.invokelatest(getfield(census, :native_coverage_records))
    observed = [normpath(record.filename) for record in records]
    @test require_exact_coverage_inventory(declaration.paths, observed) === nothing
    # CoverageTools 1.4.2 walks up to the repository root VERSION file (0.1.0) when
    # Project.toml has no [syntax] julia_version, so pass a real owned path in memory.
    planted_path =
        joinpath(repository, "src/julia/Kamerton/src/compute/backend/cpu_blas_topology.jl")
    @test planted_path in observed
    planted_source = "const _P = OncePerProcess{@NamedTuple{count::Int,basis::String}}(identity)\n"
    planted_record =
        CoverageTools.FileCoverage(planted_path, planted_source, Union{Int,Nothing}[])
    planted_failure = try
        CoverageTools.amend_coverage_from_src!(planted_record)
        nothing
    catch error
        error
    end
    # Then: every owned production file parses cleanly while the planted @NamedTuple syntax fails under CoverageTools 1.4.2.
    @test planted_failure isa Base.Meta.ParseError
    @test occursin("parsing error in $(planted_path):1", sprint(showerror, planted_failure))
end
