"""Canonical-owned selftest stored report formats; engines select admitted operations."""

_TENSORPACK = ("kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1")
_STATE = ("kamerton:optimizer_state:1.0", "application/json")
_PROTOCOL = ("kamerton:engine_protocol:1.0", "application/json")
TRAIN_INPUT_FORMATS = {
    "parameters": _TENSORPACK,
    "input": _TENSORPACK,
    "target": _TENSORPACK,
    "optimizer_state_tensorpack": _TENSORPACK,
    "optimizer_state": _STATE,
    "neuron_reset_ledger": _STATE,
    "initialization_record": ("kamerton:initialization:1.0", "application/json"),
    "freeze_selection": _PROTOCOL,
}
TRAIN_OUTPUT_FORMATS = {
    "output": _TENSORPACK,
    "backward_output": _TENSORPACK,
    "gradient_snapshot": _TENSORPACK,
    "next_parameters": _TENSORPACK,
    "next_optimizer_state_tensorpack": _TENSORPACK,
    "next_optimizer_state": _STATE,
    "next_neuron_reset_ledger": _STATE,
}


__all__ = ["TRAIN_INPUT_FORMATS", "TRAIN_OUTPUT_FORMATS"]
