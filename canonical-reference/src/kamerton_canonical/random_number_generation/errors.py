"""Random-number-generation refusal types and checked unsigned inputs."""


class RandomInputError(ValueError):
    """Refuse an invalid PRNG-001 address, range, word, or conversion input."""


class NormalSamplerWindowExhaustedError(RuntimeError):
    """Refuse when every PRNG-001 indexed normal-sampler attempt is rejected."""


def _require_unsigned(value: int, maximum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RandomInputError(f"{name} must be an unsigned integer")
    if not 0 <= value <= maximum:
        raise RandomInputError(f"{name} is out of range")
    return value
