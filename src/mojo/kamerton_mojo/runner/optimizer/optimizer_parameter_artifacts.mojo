"""Declared checkpoint output routing for optimizer and reset publications."""

from std.collections import List

from kamerton_mojo.optimizer import OptimizerStateArtifactPayloads
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage


def checkpoint_output_bytes(
    parameter_bytes: List[UInt8],
    saved: OptimizerStateArtifactPayloads,
    name: String,
    unknown_output_refusal: String,
) raises OperationFailure -> List[UInt8]:
    """Return the published bytes of one declared checkpoint output."""
    if name == "next_parameters":
        return parameter_bytes.copy()
    if name == "next_optimizer_state":
        return saved.descriptor_bytes()
    if name == "next_optimizer_state_tensorpack":
        return saved.state_tensorpack_bytes()
    if name == "next_neuron_reset_ledger":
        return saved.neuron_reset_generation_ledger_bytes()
    raise _usage(unknown_output_refusal)
