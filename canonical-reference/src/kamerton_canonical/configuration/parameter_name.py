"""Immutable GRAPH-001 parameter-name values."""

import re
from dataclasses import dataclass
from typing import Final, final

from .errors import ModelConfigurationError

_FIXED_PARAMETER_NAMES: Final = frozenset(
    {
        "final_normalization.normalization_scale",
        "input_projection.weight",
        "output_projection.bias",
        "output_projection.weight",
    }
)
_BLOCK_PARAMETER_PATTERN: Final = re.compile(
    r"blocks\.([0-9]{8})\."
    r"(down_projection\.weight|gate_projection\.weight|normalization_scale|up_projection\.weight)"
)


def _parameter_name_components(canonical_name: str) -> tuple[str, int | None] | None:
    if canonical_name in _FIXED_PARAMETER_NAMES:
        return canonical_name, None
    match = _BLOCK_PARAMETER_PATTERN.fullmatch(canonical_name)
    if match is None:
        return None
    return match.group(2), int(match.group(1))


@final
@dataclass(frozen=True, slots=True, init=False)
class ParameterName:
    """Carry exactly one canonical GRAPH-001 fixed or block parameter name."""

    canonical_name: str

    def __init__(self, canonical_name: str) -> None:
        if type(canonical_name) is not str:
            raise ModelConfigurationError("ParameterName canonical_name must be an exact string")
        if _parameter_name_components(canonical_name) is None:
            raise ModelConfigurationError("canonical_name is outside the GRAPH-001 name grammar")
        object.__setattr__(self, "canonical_name", canonical_name)


__all__ = ["ParameterName"]
