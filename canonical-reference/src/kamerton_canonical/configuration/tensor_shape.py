"""Configuration-owned immutable ARCH-001 tensor shape value."""

from dataclasses import dataclass
from typing import Final, final

from .errors import ConfigurationError

_MAXIMUM_RANK: Final = 8
_UINT64_MAXIMUM: Final = 0xFFFF_FFFF_FFFF_FFFF


def _checked_element_count(dimensions: tuple[int, ...]) -> int:
    element_count = 1
    for dimension in dimensions:
        if type(dimension) is not int:
            raise ConfigurationError("TensorShape dimensions must be unsigned 64-bit integers")
        if not 1 <= dimension <= _UINT64_MAXIMUM:
            raise ConfigurationError(
                "TensorShape dimensions must be positive unsigned 64-bit integers"
            )
        if element_count > _UINT64_MAXIMUM // dimension:
            raise ConfigurationError(
                "TensorShape element count overflows unsigned 64-bit arithmetic"
            )
        element_count *= dimension
    return element_count


@final
@dataclass(frozen=True, slots=True, init=False)
class TensorShape:
    """Carry one validated dimension sequence and its checked derived element count."""

    dimensions: tuple[int, ...]
    checked_element_count: int

    def __init__(self, dimensions: tuple[int, ...]) -> None:
        if type(dimensions) is not tuple:
            raise ConfigurationError("TensorShape dimensions must be an immutable tuple")
        if len(dimensions) > _MAXIMUM_RANK:
            raise ConfigurationError("TensorShape rank must be in [0,8]")
        element_count = _checked_element_count(dimensions)
        object.__setattr__(self, "dimensions", dimensions)
        object.__setattr__(self, "checked_element_count", element_count)

    @property
    def rank(self) -> int:
        """Return the rank derived from the sole authoritative dimension sequence."""

        return len(self.dimensions)
