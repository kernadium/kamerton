# The ordinary CPU runner consumes the same authenticated cases as other engines.
using Kamerton
using Enzyme
using Test

isdefined(@__MODULE__, :captured_test_failure) || include("../../test_support.jl")
isdefined(@__MODULE__, :authenticated_golden_case_bytes) ||
    include("../../initialization/case_test_support.jl")
isdefined(@__MODULE__, :RunnerTestSupport) || include("../execution/runner_test_support.jl")
isdefined(@__MODULE__, :backward_source_environment) ||
    include("../backward/runner_backward_fixture_support.jl")
isdefined(@__MODULE__, :train_step_golden_cell) ||
    include("runner_training_golden_support.jl")
isdefined(@__MODULE__, :calibrated_published_graph_judgment) ||
    include("../../calibrated/calibrated_graph_test_support.jl")

include("runner_train_step_golden_tests.jl")
include("../forward/runner_forward_golden_tests.jl")
include("../backward/golden_backward_test_support.jl")

@testset "Should repeat and independently judge the two BF16 backward outputs when OpenBLAS runs case 1a without a cache" begin
    # Given: the registered OpenBLAS route and the authenticated MSE workload.
    execution = calibrated_execution_for_backend(Kamerton.cpu_blas_backend())
    # When: prepare ordinary backward without providing a cache.
    fixture = golden_backward_fixture(execution)
    # Then: it repeats its own bytes and every published role goes to the independent judge.
    assert_golden_backward(fixture, runner_backward_execute)
end

include("../initialization/runner_initialization_tests.jl")
include("../initialization/runner_initialization_process_tests.jl")
