"""Single GRAPH-001 ascending forward step order shared by CPU and MAX GPU.

Every forward path (CPU forward, MAX GPU full-graph forward, and MAX GPU
reusing prediction) implements GraphForwardPort and executes through
execute_graph_forward so step order lives in one place.
"""


trait GraphForwardPort:
    """Backend storage and primitive-launch port for one GRAPH-001 forward."""

    def project_input(mut self) raises:
        ...

    def normalize_block(mut self, block_index: Int) raises:
        ...

    def project_up(mut self, block_index: Int) raises:
        ...

    def project_gate(mut self, block_index: Int) raises:
        ...

    def apply_swiglu(mut self, block_index: Int) raises:
        ...

    def project_down(mut self, block_index: Int) raises:
        ...

    def add_residual(mut self, block_index: Int) raises:
        ...

    def finish_block(mut self, block_index: Int) raises:
        ...

    def normalize_final(mut self) raises:
        ...

    def project_output_biased(mut self) raises:
        ...

    def project_output_bias_free(mut self) raises:
        ...


def execute_graph_forward[
    Port: GraphForwardPort
](mut port: Port, block_count: Int, output_bias: Bool) raises:
    """Run the complete GRAPH-001 ascending forward step order."""

    port.project_input()
    for block_index in range(block_count):
        port.normalize_block(block_index)
        port.project_up(block_index)
        port.project_gate(block_index)
        port.apply_swiglu(block_index)
        port.project_down(block_index)
        port.add_residual(block_index)
        port.finish_block(block_index)
    port.normalize_final()
    if output_bias:
        port.project_output_biased()
    else:
        port.project_output_bias_free()
