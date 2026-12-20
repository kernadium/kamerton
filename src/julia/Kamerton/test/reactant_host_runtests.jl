import Logging, StyledStrings
using Kamerton
using Test

isdefined(@__MODULE__, :KamertonReactantHost) ||
    include("../src/runner/reactant/reactant_host.jl")
using .KamertonReactantHost

const _REACTANT_HOST_TEST_SHARD_COUNT = 4
const _REACTANT_HOST_SUITE_NAME = "Should execute Reactant host boundaries when Reactant is not loaded"

include("shard_runner_support.jl")

selected_shard = _requested_test_shard(ARGS, _REACTANT_HOST_TEST_SHARD_COUNT)
cpu_only = "--cpu-only" in ARGS
if selected_shard === nothing
    _run_test_shards(
        @__FILE__,
        _REACTANT_HOST_SUITE_NAME,
        _REACTANT_HOST_TEST_SHARD_COUNT;
        extra_args = cpu_only ? ["--cpu-only"] : String[],
    )
else
    @testset "Should execute Reactant host boundaries when Reactant is not loaded" begin
        # Given: the shared core and host module without loading Reactant
        include("test_support.jl")
        include("optimizer/optimizer_test_support.jl")
        include("initialization/case_test_support.jl")
        include("engine/engine_test_support.jl")
        include("runner/execution/runner_test_support.jl")
        include("runner/capabilities/runner_capability_test_support.jl")
        include("runner/execution/runner_graph_fixture_support.jl")
        include("runner/backward/runner_backward_fixture_support.jl")
        include("optimizer/native/native_phase_test_support.jl")
        include("runner/training/runner_training_golden_support.jl")
        include("runner/execution/runner_resident_training_test_support.jl")
        include("calibrated/calibrated_graph_test_support.jl")
        include("reactant_host/reactant_lifecycle_test_support.jl")
        include("reactant_host/reactant_runner_test_support.jl")

        # When: existing lazy runtime/loader, host-program, and runner refusal boundaries execute
        if selected_shard == 0 || selected_shard == 1
            include("reactant_host/deprecation_fixture_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 2
            include("reactant_host/reactant_backend_tests.jl")
            if cpu_only
                println("Skipping reactant_hip_bridge_tests.jl (--cpu-only)")
            else
                include("reactant_host/reactant_hip_bridge_tests.jl")
            end
            include("reactant_host/reactant_rocm_location_tests.jl")
            include("reactant_host/reactant_environment_tests.jl")
            include("reactant_host/reactant_autotune_cache_tests.jl")
            include("reactant_host/reactant_autotune_level_zero_tests.jl")
            include("reactant_host/reactant_cpu_tests.jl")
            include("reactant_host/reactant_cpu_target_and_launcher_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 3
            include("reactant_host/ordinary_trajectory_wiring_tests.jl")
            include("reactant_host/ordinary_coverage_selection_tests.jl")
            include("reactant_host/ordinary_trajectory_cli_tests.jl")
            include("reactant_host/ordinary_phase_cli_tests.jl")
            include("reactant_host/reactant_runner_boundary_tests.jl")
            include("runner/selftest/runner_selftest_roster_tests.jl")
            include("runner/training/runner_training_state_residency_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 4
            include("reactant_host/reactant_runner_capabilities_tests.jl")
            include("reactant_host/reactant_runner_execution_tests.jl")
            include("reactant_host/reactant_runner_publication_tests.jl")
            include("reactant_host/reactant_runner_selftest_and_products_tests.jl")
            include("reactant_host/rocm_runner_signal_tests.jl")
            include("port_operation_ambiguity_tests.jl")
        end

        # Then: shared executor ownership stays on Kamerton and Reactant remains unloaded
        @test parentmodule(Kamerton._RunnerForwardExecutor) === Kamerton
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end
