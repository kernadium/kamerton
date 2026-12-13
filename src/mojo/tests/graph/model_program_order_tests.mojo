"""Tests for the single GRAPH-001 forward and reverse step-order programs."""

from std.collections import List
from std.testing import TestSuite, assert_equal, assert_true

from kamerton_mojo.engine.model_program.model_backward_program import (
    GraphBackwardPort,
    execute_graph_backward,
)
from kamerton_mojo.engine.model_program.model_forward_program import (
    GraphForwardPort,
    execute_graph_forward,
)


struct _RecordingGraphPort(GraphBackwardPort, GraphForwardPort, Movable):
    var steps: List[String]
    var fail_on_step: String
    var failure_prefix: String

    def __init__(
        out self,
        fail_on_step: String = "",
        failure_prefix: String = "forced_failure",
    ):
        self.steps = List[String]()
        self.fail_on_step = fail_on_step
        self.failure_prefix = failure_prefix

    def _record(mut self, name: String) raises:
        self.steps.append(name)
        if self.fail_on_step != "" and name == self.fail_on_step:
            raise Error(self.failure_prefix + ":" + name)

    def project_input(mut self) raises:
        self._record("project_input")

    def normalize_block(mut self, block_index: Int) raises:
        self._record("norm:" + String(block_index))

    def project_up(mut self, block_index: Int) raises:
        self._record("up:" + String(block_index))

    def project_gate(mut self, block_index: Int) raises:
        self._record("gate:" + String(block_index))

    def apply_swiglu(mut self, block_index: Int) raises:
        self._record("swiglu:" + String(block_index))

    def project_down(mut self, block_index: Int) raises:
        self._record("down:" + String(block_index))

    def add_residual(mut self, block_index: Int) raises:
        self._record("res:" + String(block_index))

    def finish_block(mut self, block_index: Int) raises:
        self._record("finish:" + String(block_index))

    def normalize_final(mut self) raises:
        self._record("norm_final")

    def project_output_biased(mut self) raises:
        self._record("out_biased")

    def project_output_bias_free(mut self) raises:
        self._record("out_bias_free")

    def backward_loss(mut self) raises:
        self._record("loss")

    def backward_output_biased(mut self) raises:
        self._record("out_biased")

    def backward_output_bias_free(mut self) raises:
        self._record("out_bias_free")

    def backward_final_normalization(mut self) raises:
        self._record("norm_final")

    def backward_block_residual_and_down(mut self, block_index: Int) raises:
        self._record("res_down:" + String(block_index))

    def backward_block_swiglu(mut self, block_index: Int) raises:
        self._record("swiglu:" + String(block_index))

    def backward_block_up_projection(mut self, block_index: Int) raises:
        self._record("up:" + String(block_index))

    def backward_block_gate_projection(mut self, block_index: Int) raises:
        self._record("gate:" + String(block_index))

    def backward_block_sum_branches(mut self, block_index: Int) raises:
        self._record("sum:" + String(block_index))

    def backward_block_normalization_and_bypass(
        mut self, block_index: Int
    ) raises:
        self._record("norm_bypass:" + String(block_index))

    def backward_input_projection(mut self) raises:
        self._record("input_proj")


def _assert_steps(actual: List[String], expected: List[String]) raises:
    assert_equal(len(actual), len(expected))
    for index in range(len(expected)):
        assert_equal(actual[index], expected[index])


def test_should_execute_graph_forward_in_ascending_order_when_output_bias_toggles() raises:
    # Given: Two recording ports for biased and bias-free forward graphs.
    var biased = _RecordingGraphPort()
    var bias_free = _RecordingGraphPort()
    var expected_biased: List[String] = [
        "project_input",
        "norm:0",
        "up:0",
        "gate:0",
        "swiglu:0",
        "down:0",
        "res:0",
        "finish:0",
        "norm:1",
        "up:1",
        "gate:1",
        "swiglu:1",
        "down:1",
        "res:1",
        "finish:1",
        "norm_final",
        "out_biased",
    ]
    var expected_free = expected_biased.copy()
    expected_free[len(expected_free) - 1] = "out_bias_free"

    # When: execute_graph_forward runs with output_bias enabled and disabled.
    execute_graph_forward(biased, 2, True)
    execute_graph_forward(bias_free, 2, False)

    # Then: Every step executes in exact ascending GRAPH-001 order.
    _assert_steps(biased.steps, expected_biased)
    _assert_steps(bias_free.steps, expected_free)


def test_should_execute_graph_backward_in_reverse_order_when_output_bias_toggles() raises:
    # Given: Two recording ports for biased and bias-free backward graphs.
    var biased = _RecordingGraphPort()
    var bias_free = _RecordingGraphPort()
    var expected_biased: List[String] = [
        "loss",
        "out_biased",
        "norm_final",
        "res_down:1",
        "swiglu:1",
        "up:1",
        "gate:1",
        "sum:1",
        "norm_bypass:1",
        "res_down:0",
        "swiglu:0",
        "up:0",
        "gate:0",
        "sum:0",
        "norm_bypass:0",
        "input_proj",
    ]
    var expected_free = expected_biased.copy()
    expected_free[1] = "out_bias_free"

    # When: execute_graph_backward runs with output_bias enabled and disabled.
    execute_graph_backward(biased, 2, True)
    execute_graph_backward(bias_free, 2, False)

    # Then: Every step executes in exact reverse GRAPH-001 order.
    _assert_steps(biased.steps, expected_biased)
    _assert_steps(bias_free.steps, expected_free)


def test_should_abort_graph_step_order_when_port_step_raises() raises:
    # Given: Forward and backward recording ports configured to fail mid-graph.
    var fwd = _RecordingGraphPort("swiglu:0", "forced_forward_failure")
    var bwd = _RecordingGraphPort("up:1", "forced_backward_failure")
    var fwd_message = String("")
    var bwd_message = String("")

    # When: The failing step is reached in each program.
    try:
        execute_graph_forward(fwd, 2, True)
    except error:
        fwd_message = String(error)
    try:
        execute_graph_backward(bwd, 2, False)
    except error:
        bwd_message = String(error)

    # Then: Both programs abort immediately without running later steps.
    assert_true("forced_forward_failure:swiglu:0" in fwd_message)
    var expected_fwd: List[String] = [
        "project_input",
        "norm:0",
        "up:0",
        "gate:0",
        "swiglu:0",
    ]
    _assert_steps(fwd.steps, expected_fwd)
    assert_true("forced_backward_failure:up:1" in bwd_message)
    var expected_bwd: List[String] = [
        "loss",
        "out_bias_free",
        "norm_final",
        "res_down:1",
        "swiglu:1",
        "up:1",
    ]
    _assert_steps(bwd.steps, expected_bwd)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
