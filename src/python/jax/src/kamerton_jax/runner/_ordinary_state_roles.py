"""JAX-owned closed ordinary state role formats, not a shared admission mechanism."""

from kamerton_python_shared.runner.artifact_formats import (
    INITIALIZATION_FORMAT,
    OPTIMIZER_STATE_FORMAT,
    PROTOCOL_FORMAT,
    TENSORPACK_FORMAT,
)

STATE_INPUT_FORMATS = {
    "parameters": TENSORPACK_FORMAT,
    "optimizer_state_tensorpack": TENSORPACK_FORMAT,
    "optimizer_state": OPTIMIZER_STATE_FORMAT,
    "neuron_reset_ledger": OPTIMIZER_STATE_FORMAT,
    "initialization_record": INITIALIZATION_FORMAT,
}
TRAIN_INPUT_FORMATS = {
    **STATE_INPUT_FORMATS,
    "input": TENSORPACK_FORMAT,
    "target": TENSORPACK_FORMAT,
    "freeze_selection": PROTOCOL_FORMAT,
}
STATE_OUTPUT_FORMATS = {
    "next_" + role: STATE_INPUT_FORMATS[role]
    for role in (
        "parameters",
        "optimizer_state_tensorpack",
        "optimizer_state",
        "neuron_reset_ledger",
    )
}
TRAIN_OUTPUT_FORMATS = {
    **STATE_OUTPUT_FORMATS,
    "output": TENSORPACK_FORMAT,
    "backward_output": TENSORPACK_FORMAT,
    "gradient_snapshot": TENSORPACK_FORMAT,
}
RESET_INPUT_FORMATS = {**STATE_INPUT_FORMATS, "reset_selection": PROTOCOL_FORMAT}
RESET_OUTPUT_FORMATS = {**STATE_OUTPUT_FORMATS, "neuron_reset_event": PROTOCOL_FORMAT}
