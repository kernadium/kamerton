# Exercise the public OpenBLAS runner, including its input and publication boundaries.
using Kamerton
using Enzyme
using Test

isdefined(@__MODULE__, :captured_test_failure) || include("../../test_support.jl")
isdefined(@__MODULE__, :optimizer_test_record) ||
    include("../../optimizer/optimizer_test_support.jl")
isdefined(@__MODULE__, :engine_tensor_view) ||
    include("../../engine/engine_test_support.jl")
isdefined(@__MODULE__, :RunnerTestSupport) || include("runner_test_support.jl")
isdefined(@__MODULE__, :capability_fixture) ||
    include("../capabilities/runner_capability_test_support.jl")
isdefined(@__MODULE__, :native_phase_artifact) ||
    include("../../optimizer/native/native_phase_test_support.jl")
isdefined(@__MODULE__, :runner_forward_fixture) ||
    include("runner_graph_fixture_support.jl")
isdefined(@__MODULE__, :backward_source_environment) ||
    include("../backward/runner_backward_fixture_support.jl")
isdefined(@__MODULE__, :train_step_golden_cell) ||
    include("../training/runner_training_golden_support.jl")
isdefined(@__MODULE__, :KamertonReactantHost) ||
    include("../../../src/runner/reactant/reactant_host.jl")

@testset "Should enforce input and publication contracts when the ordinary OpenBLAS commands run" begin
    # Given: an OpenBLAS executor and the public request and artifact fixtures loaded above.
    # When: the forward, backward and session suites send valid and malformed commands.
    include("../forward/runner_forward_error_tests.jl")
    include("../forward/runner_forward_process_tests.jl")
    include("../session/cpu_forward_session_tests.jl")
    include("../backward/runner_backward_admission_tests.jl")
    # Then: the suites check the returned artifacts, publication refusals and capability evidence.
    include("../backward/runner_backward_publication_tests.jl")
    include("../backward/runner_backward_process_tests.jl")
    include("../forward/runner_forward_tests.jl")
    include("../cache/runner_cache_tests.jl")
    include("../cache/cpu_cache_replay_tests.jl")
    include("../inspection/runner_inspect_tests.jl")
    include("../diagnostics/runner_diagnostic_capture_tests.jl")
    include("../selftest/runner_selftest_optimizer_judge_tests.jl")
    include("../selftest/runner_selftest_execution_tests.jl")
    include("../capabilities/runner_capabilities_tests.jl")
end
