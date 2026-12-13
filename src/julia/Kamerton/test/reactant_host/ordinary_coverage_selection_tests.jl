# This private module loads a copy of the real selector against test-only leaf files, not a GPU.
module OrdinaryRocmSelectionProbe
using Test
const selected_files = String[]
end

@testset "Should run every ordinary ROCm group and reject empty groups when release coverage is selected" begin
    # Given: the real selector with four tiny, distinguishable stand-ins for device tests.
    real_entry = normpath(joinpath(@__DIR__, "..", "reactant"))
    expected = [
        "ordinary_optimizer_comparison_tests.jl",
        "ordinary_graph_comparison_tests.jl",
        "ordinary_adversary_comparison_tests.jl",
        "ordinary_trajectory_comparison_tests.jl",
    ]
    mktempdir() do test_root
        entry = mkpath(joinpath(test_root, "reactant"))
        groups = mkpath(joinpath(entry, "ordinary"))
        selector = joinpath(groups, "release_coverage.jl")
        cp(joinpath(real_entry, "ordinary", basename(selector)), selector)
        for fixture in (
            "optimizer/optimizer_test_support.jl",
            "initialization/case_test_support.jl",
            "reactant/canonical/test_support.jl",
        )
            path = joinpath(test_root, fixture)
            mkpath(dirname(path))
            touch(path)
        end
        for filename in expected
            @test isfile(joinpath(real_entry, "ordinary", filename))
            write(
                joinpath(groups, filename),
                "push!(selected_files, basename(@__FILE__))\n@test last(selected_files) == $(repr(filename))\n",
            )
        end
        probe = OrdinaryRocmSelectionProbe
        Base.include(probe, selector)
        run =
            enabled ->
                Base.invokelatest(() -> probe.run_ordinary_rocm_release_coverage(enabled))
        try
            # When: the fast run selects none; release coverage visits every real group name.
            run(false)
            @test isempty(probe.selected_files)
            run(true)
            @test probe.selected_files == expected

            # Then: including an existing file that runs zero assertions fails the release selection.
            empty!(probe.selected_files)
            write(
                joinpath(groups, first(expected)),
                "push!(selected_files, basename(@__FILE__))\n",
            )
            @test_throws "no passing assertions in the ordinary ROCm optimizer group" run(
                true,
            )
            @test probe.selected_files == [first(expected)]
        finally
            empty!(probe.selected_files)
        end
    end
end
