"""Physical transport controls; the nonzero fixture is not a training-history claim."""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelLossInput,
)
from kamerton_mojo.engine.state import capture_parameters
from kamerton_mojo.optimizer.state_support.state_payload_identity import _hash
from tests.engine.engine_state_dump_tests import _dump
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import (
    _gpu_engine,
    _input_values,
    _mse_target_values,
)
from tests.max_gpu.optimizer.max_gpu_optimizer_checkpoint_phases import (
    _exercise_checkpoint,
)


def test_should_load_nonzero_fp32_checkpoint_then_continue_when_transporting_nonzero_adamw32_state() raises:
    # Given: An authenticated nonzero AdamW32 transport fixture, not a training-history claim.
    # When: It loads, rejects adjacent faults, continues, publishes, and resumes.
    _exercise_checkpoint[False]()
    # Then: Every helper checks exact state bytes, continuity, and update counts.


def test_should_load_nonzero_q8_checkpoint_then_continue_when_transporting_nonzero_hybrid_state() raises:
    # Given: An authenticated nonzero hybrid q8 transport fixture, not a history claim.
    # When: It loads, rejects adjacent faults, continues, publishes, and resumes.
    _exercise_checkpoint[True]()
    # Then: Every helper checks exact q8 bytes, continuity, and update counts.


def _exercise_bare_graph[dtype: DType]() raises:
    var model = _model(output_width=3)
    var initialized = _initialize(model, UInt64(7))
    var captured = _dump(initialized)
    var digest: String
    try:
        digest = _hash(captured.bytes())
    except _:
        raise Error("bare_graph_digest_refused")
    var bare: InitializedEngine
    try:
        bare = capture_parameters(
            model, captured.bytes(), UInt64(len(captured.bytes())), digest
        )
    except _:
        raise Error("bare_graph_capture_refused")
    assert_equal(bare.has_initialization_input(), False)
    var gpu = _gpu_engine[dtype](bare, _workload(2))
    assert_equal(gpu.has_parameter_seed(), False)
    var result = gpu.execute_forward(
        _input_values(),
        "bare-graph",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    assert_equal(len(result.output_bits), 6)
    assert_equal(len(result.loss_bits), 1)
    var snapshot = gpu.capture_terminal_parameters()
    assert_equal(snapshot.has_initialization_input(), False)
    assert_equal(
        snapshot.parameter_fingerprint_sha256(),
        bare.parameter_fingerprint_sha256(),
    )


def test_should_execute_fp32_bare_graph_without_inventing_seed_when_captured_parameters_have_no_lineage() raises:
    # Given: Captured bare parameters without an authenticated initialization seed.
    # When: Ordinary graph execution and terminal capture are exercised.
    _exercise_bare_graph[DType.float32]()
    # Then: The helper checks exact captures without inventing initialization lineage.


def test_should_execute_bf16_bare_graph_without_inventing_seed_when_captured_parameters_have_no_lineage() raises:
    # Given: Captured bare parameters without an authenticated initialization seed.
    # When: Ordinary graph execution and terminal capture are exercised.
    _exercise_bare_graph[DType.bfloat16]()
    # Then: The helper checks exact captures without inventing initialization lineage.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
