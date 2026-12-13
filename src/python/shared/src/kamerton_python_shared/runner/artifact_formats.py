"""Shared Python family protocol artifact contracts, media types, and fixed seed input."""

from types import MappingProxyType
from typing import Final

import rfc8785

PROTOCOL_CONTRACT: Final[str] = "kamerton:engine_protocol:1.0"
TENSORPACK_CONTRACT: Final[str] = "kamerton:tensorpack:1.0"
TENSORPACK_MEDIA_TYPE: Final[str] = "application/vnd.kamerton.tensorpack.v1"
OPTIMIZER_STATE_CONTRACT: Final[str] = "kamerton:optimizer_state:1.0"
INITIALIZATION_CONTRACT: Final[str] = "kamerton:initialization:1.0"
JSON_MEDIA_TYPE: Final[str] = "application/json"

PROTOCOL_FORMAT: Final[tuple[str, str]] = (PROTOCOL_CONTRACT, JSON_MEDIA_TYPE)
TENSORPACK_FORMAT: Final[tuple[str, str]] = (TENSORPACK_CONTRACT, TENSORPACK_MEDIA_TYPE)
OPTIMIZER_STATE_FORMAT: Final[tuple[str, str]] = (OPTIMIZER_STATE_CONTRACT, JSON_MEDIA_TYPE)
INITIALIZATION_FORMAT: Final[tuple[str, str]] = (INITIALIZATION_CONTRACT, JSON_MEDIA_TYPE)

INIT_GRAPH_OUTPUT_FORMATS: Final[MappingProxyType[str, tuple[str, str]]] = MappingProxyType(
    {
        "initial_parameters": TENSORPACK_FORMAT,
        "initialization_record": INITIALIZATION_FORMAT,
    }
)
INIT_TRAINING_OUTPUT_FORMATS: Final[MappingProxyType[str, tuple[str, str]]] = MappingProxyType(
    {
        **INIT_GRAPH_OUTPUT_FORMATS,
        "initial_optimizer_state": OPTIMIZER_STATE_FORMAT,
        "initial_optimizer_state_tensorpack": TENSORPACK_FORMAT,
        "initial_neuron_reset_ledger": OPTIMIZER_STATE_FORMAT,
    }
)

_MAXIMUM_PARAMETER_SEED: Final[int] = 0xFFFF_FFFF_FFFF_FFFF


def encode_initialization_input(parameter_seed: int) -> bytes:
    """Encode one unsigned 64-bit seed as the canonical one-field JSON input."""
    if type(parameter_seed) is not int or not 0 <= parameter_seed <= _MAXIMUM_PARAMETER_SEED:
        raise ValueError("parameter_seed must be an unsigned 64-bit integer")
    return rfc8785.dumps({"parameter_seed": f"0x{parameter_seed:016x}"})


INITIALIZATION_INPUT_BYTE_COUNT: Final[int] = len(encode_initialization_input(0))
