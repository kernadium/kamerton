"""Single GRAPH-001 reverse step order shared by CPU and MAX GPU.

Both CPU backward and MAX GPU full-graph backward implement GraphBackwardPort
and execute through execute_graph_backward so reverse step order lives once.
"""


trait GraphBackwardPort:
    """Backend storage and primitive-launch port for one GRAPH-001 reverse."""

    def backward_loss(mut self) raises:
        ...

    def backward_output_biased(mut self) raises:
        ...

    def backward_output_bias_free(mut self) raises:
        ...

    def backward_final_normalization(mut self) raises:
        ...

    def backward_block_residual_and_down(mut self, block_index: Int) raises:
        ...

    def backward_block_swiglu(mut self, block_index: Int) raises:
        ...

    def backward_block_up_projection(mut self, block_index: Int) raises:
        ...

    def backward_block_gate_projection(mut self, block_index: Int) raises:
        ...

    def backward_block_sum_branches(mut self, block_index: Int) raises:
        ...

    def backward_block_normalization_and_bypass(
        mut self, block_index: Int
    ) raises:
        ...

    def backward_input_projection(mut self) raises:
        ...


def execute_graph_backward[
    Port: GraphBackwardPort
](mut port: Port, block_count: Int, output_bias: Bool) raises:
    """Run the complete GRAPH-001 reverse step order."""

    port.backward_loss()
    if output_bias:
        port.backward_output_biased()
    else:
        port.backward_output_bias_free()
    port.backward_final_normalization()
    for block_index in range(block_count - 1, -1, -1):
        port.backward_block_residual_and_down(block_index)
        port.backward_block_swiglu(block_index)
        port.backward_block_up_projection(block_index)
        port.backward_block_gate_projection(block_index)
        port.backward_block_sum_branches(block_index)
        port.backward_block_normalization_and_bypass(block_index)
    port.backward_input_projection()
