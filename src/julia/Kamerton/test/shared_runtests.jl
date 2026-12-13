import Logging, StyledStrings
using Kamerton
using Test

const _SHARED_TEST_SHARD_COUNT = 8
const _SHARED_SUITE_NAME = "Should execute shared contracts when no backend extension is loaded"

include("shard_runner_support.jl")

selected_shard = _requested_test_shard(ARGS, _SHARED_TEST_SHARD_COUNT)
if selected_shard === nothing
    _run_test_shards(@__FILE__, _SHARED_SUITE_NAME, _SHARED_TEST_SHARD_COUNT)
else
    @testset "Should execute shared contracts when no backend extension is loaded" begin
        # Given: only the shared package and authenticated backend-neutral fixtures
        include("test_support.jl")
        include("optimizer/optimizer_test_support.jl")
        include("initialization/case_test_support.jl")
        include("engine/engine_test_support.jl")
        include("runner/execution/runner_test_support.jl")
        include("runner/capabilities/runner_capability_test_support.jl")
        include("optimizer/native/native_phase_test_support.jl")
        include("runner/execution/runner_graph_fixture_support.jl")
        include("runner/backward/runner_backward_fixture_support.jl")

        # When: every shared contract executes without backend extensions
        if selected_shard == 0 || selected_shard == 1
            include("calibrated/calibrated_graph_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 2
            include("calibrated/calibrated_optimizer_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 3
            include("diagnostics/diagnostic_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 4
            include("runner/forward/runner_forward_sequence_tests.jl")
            include("runner/execution/runner_executor_boundary_tests.jl")
            include("runner/request/runner_request_tests.jl")
            include("runner/session/runner_session_tests.jl")
            include("runner/execution/runner_ordinary_streams_tests.jl")
            include("runner/execution/runner_native_sources_tests.jl")
            include("runner/execution/runner_execution_tests.jl")
            include("runner/publication/runner_publication_tests.jl")
            include("runner/file_system/runner_file_system_writer_tests.jl")
            include("runner/execution/runner_contract_repair_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 5
            include("optimizer/optimizer_integrity_tests.jl")
            include("optimizer/optimizer_q8_zero_free_tests.jl")
            include("optimizer/optimizer_q8_hard_cases_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 6
            include("configuration/configuration_tests.jl")
            include("configuration/repeatability_transition_tests.jl")
            include("configuration/configuration_identity_tests.jl")
            include("runner/snapshot_consumed_versions_tests.jl")
            include("initialization/semantic_record_versions_tests.jl")
            include("runner/snapshot_retained_asset_identity_tests.jl")
            include("golden_configuration_tests.jl")
            include("calibrated/cpu_topology_and_kernel_tests.jl")
            include("calibrated/compute_host_contract_tests.jl")
            include("calibrated/compute_cache_host_tests.jl")
            include("source_audit_unit_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 7
            include("random_number_generation_tests.jl")
            include("strict_math_fixture_tests.jl")
            include("normal_conversion_tests.jl")
            include("initialization/parameter_initialization_tests.jl")
            include("initialization/parameter_materialization_tests.jl")
            include("initialization/neuron_reset_tests.jl")
            include("initialization/neuron_reset_materialization_tests.jl")
            include("engine/engine_ownership_tests.jl")
            include("engine/engine_checkpoint_tests.jl")
        end
        if selected_shard == 0 || selected_shard == 8
            include("data_type/data_type_tests.jl")
            include("data_type/data_type_binding_tests.jl")
            include("data_type/data_type_finite_binding_tests.jl")
            include("tensor_view/tensor_view_tests.jl")
            include("tensor_view/tensor_view_lifetime_tests.jl")
            include("data_type/data_type_tensor_conversion_tests.jl")
            include("scalar_conversion_asset_binding_tests.jl")
            include("tensorpack_tests.jl")
            include("port_operation_ambiguity_tests.jl")
        end

        # Then: this suite keeps Kamerton's shared executor ownership and loads no vendor runtime
        @test parentmodule(Kamerton._RunnerForwardExecutor) === Kamerton
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end
