# Training, apply, reset and continuation through the public CPU runner. Reactant's
# host adapter is used only for the explicit wrong-route and failing-port controls.
using Kamerton
using Enzyme
using SHA: sha256
using Test

isdefined(@__MODULE__, :captured_test_failure) || include("../../test_support.jl")
isdefined(@__MODULE__, :optimizer_test_record) ||
    include("../../optimizer/optimizer_test_support.jl")
isdefined(@__MODULE__, :authenticated_golden_case_bytes) ||
    include("../../initialization/case_test_support.jl")
isdefined(@__MODULE__, :RunnerTestSupport) || include("../execution/runner_test_support.jl")
isdefined(@__MODULE__, :backward_source_environment) ||
    include("../backward/runner_backward_fixture_support.jl")
isdefined(@__MODULE__, :train_step_golden_cell) ||
    include("runner_training_golden_support.jl")
isdefined(@__MODULE__, :assert_stamped_backward_input) ||
    include("../../calibrated/calibrated_graph_test_support.jl")
isdefined(@__MODULE__, :reset_golden_inputs) ||
    include("../../optimizer/optimizer_golden_test_support.jl")
isdefined(@__MODULE__, :KamertonReactantHost) ||
    include("../../../src/runner/reactant/reactant_host.jl")
isdefined(@__MODULE__, :native_phase_fixture) ||
    include("../../optimizer/native/native_phase_test_support.jl")
include("../../optimizer/native/cpu_optimizer_phase_test_support.jl")

@testset "Should preserve optimizer and reset state when ordinary CPU commands run" begin
    # Given: a CPU runner and the optimizer fixtures loaded for its two storage modes.
    include("../../optimizer/optim_tests.jl")
    include("../../optimizer/optimizer_freeze_checkpoint_tests.jl")
    # When: apply, freeze, reset and continue through the CPU entry points.
    @testset "Should preserve the CPU checkpoint when an update is refused and frozen parameters are thawed [$variant]" for variant in
                                                                                                                            (
        :adamw32,
        :hybrid_blockwise_adamw8bit,
    )
        # Given: the real OpenBLAS executor and a training configuration for this optimizer.
        execution = optimizer_test_record().execution_configuration
        # When: submit a rejected update, then retry, freeze and thaw.
        # Then: the helper compares original checkpoint bytes and the independently expected ages.
        assert_optimizer_freeze_and_retry(Kamerton.cpu_blas_backend(), execution, variant)
    end
    include("../../optimizer/optimizer_q8_contract_tests.jl")
    include("../../configuration/optimizer_replay_provenance_tests.jl")
    include("../../optimizer/optimizer_reset_generation_tests.jl")
    include("../../optimizer/native/native_optimizer_phase_tests.jl")
    include("../apply/runner_apply_optimizer_tests.jl")
    include("../reset/runner_reset_neurons_tests.jl")
    # Then: the continuation and adoption suites judge the published state and replayed results.
    include("runner_train_tests.jl")
    include("cpu_training_adoption_tests.jl")
    include("runner_train_refusal_tests.jl")
    include("runner_training_continuation_tests.jl")
    include("runner_cyclic_train_provenance_tests.jl")
    include("../session/cpu_training_session_tests.jl")
    include("../execution/runner_graph_reset_adoption_tests.jl")
    include("../backward/runner_backward_adoption_tests.jl")
    include("../forward/runner_forward_adoption_tests.jl")
end
