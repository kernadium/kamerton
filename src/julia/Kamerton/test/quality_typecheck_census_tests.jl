# Run by every quality.jl typecheck gate, which loads JET from the pinned quality depot.
# Negative control for the analysis census guard (quality_typecheck_census): JET finds a
# package's definitions through Revise, and Revise cannot find the files of a package that was
# loaded without a package image before it, as every package was in the from-source rows.
using Test

const QUALITY_CENSUS_FIXTURE =
    Base.PkgId(Base.UUID("0f3c6c52-4a5e-4b7b-9a0e-6b2f3f7c8d41"), "KamertonCensusFixture")

"""Write a one-definition package that never gets a package image (`__precompile__(false)`)."""
function quality_census_fixture(root)
    name = QUALITY_CENSUS_FIXTURE.name
    source = mkpath(joinpath(root, name, "src"))
    write(
        joinpath(root, name, "Project.toml"),
        "name = \"$name\"\nuuid = \"$(QUALITY_CENSUS_FIXTURE.uuid)\"\n",
    )
    write(
        joinpath(source, "$name.jl"),
        "__precompile__(false)\nmodule $name\nfixture_value(value::Int) = value + 1\nend\n",
    )
    return root
end

@testset "Should refuse a typecheck when JET analyzed none of a package's definitions" begin
    # Given: a one-definition package without a package image, analyzed in a fresh process
    # that loads it before JET (as the from-source rows loaded every package), and loaded
    # here after JET. The folder stays until exit: Revise watches the files loaded here.
    root = quality_census_fixture(mktempdir())
    script = """
        pushfirst!(LOAD_PATH, $(repr(root)))
        fixture = Base.require($(repr(QUALITY_CENSUS_FIXTURE)))
        using JET
        JET.report_package(fixture; target_modules = (fixture,), toplevel_logger = stdout)
        """
    project = Base.active_project()
    command = `$(Base.julia_cmd()) --history-file=no --project=$project -e $script`
    census_loaded_before_jet = read(command, String)
    pushfirst!(LOAD_PATH, root)
    fixture_loaded_after_jet = try
        Base.require(QUALITY_CENSUS_FIXTURE)
    finally
        popfirst!(LOAD_PATH)
    end
    # When: the gate's census guard reads JET's analysis of each.
    refusal = try
        quality_typecheck_census(QUALITY_CENSUS_FIXTURE.name, census_loaded_before_jet)
        nothing
    catch error
        error
    end
    analysis =
        quality_typecheck_component(fixture_loaded_after_jet, (fixture_loaded_after_jet,))
    # Then: the analysis of nothing fails the gate; the same package's real analysis passes.
    @test refusal isa ErrorException
    @test refusal.msg == "JET analyzed none of the definitions of KamertonCensusFixture"
    @test isempty(JET.get_reports(analysis))
end
