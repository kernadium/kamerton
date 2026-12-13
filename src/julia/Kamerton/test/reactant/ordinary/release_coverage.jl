using Test

function run_nonempty_rocm_group(name, run_cases)
    result =
        @testset "Should exercise the $name comparisons when ordinary ROCm release coverage is selected" begin
            # Given: one named group from the ordinary release coverage entry.
            # When: execute that group's original test files in this testset.
            run_cases()
            # Then: only their own assertions contribute to the nonempty check below.
        end
    counts = Test.get_test_counts(result)
    counts.passes + counts.cumulative_passes > 0 ||
        error("no passing assertions in the ordinary ROCm $name group")
    return nothing
end

function prepare_ordinary_rocm_fixtures()
    isdefined(@__MODULE__, :optimizer_test_record) ||
        include(joinpath(@__DIR__, "../../optimizer/optimizer_test_support.jl"))
    isdefined(@__MODULE__, :initialization_golden_case) ||
        include(joinpath(@__DIR__, "../../initialization/case_test_support.jl"))
    isdefined(@__MODULE__, :reactant_canonical_lifecycle_request) ||
        include(joinpath(@__DIR__, "../canonical/test_support.jl"))
    return nothing
end

"""The instrumented ROCm entry runs the ordinary cross-process comparisons; a fast run does not."""
function run_ordinary_rocm_release_coverage(
    coverage_enabled = Base.JLOptions().code_coverage != 0,
)
    coverage_enabled || return nothing
    prepare_ordinary_rocm_fixtures()
    groups = (
        "optimizer" =>
            () -> include(joinpath(@__DIR__, "ordinary_optimizer_comparison_tests.jl")),
        "graph" =>
            () -> include(joinpath(@__DIR__, "ordinary_graph_comparison_tests.jl")),
        "adversary" =>
            () -> include(joinpath(@__DIR__, "ordinary_adversary_comparison_tests.jl")),
        "trajectory" =>
            () ->
                include(joinpath(@__DIR__, "ordinary_trajectory_comparison_tests.jl")),
    )
    isempty(groups) && error("no ordinary ROCm release groups selected")
    for (name, run_cases) in groups
        run_nonempty_rocm_group(name, run_cases)
    end
    return nothing
end
