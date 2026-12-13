"""Lexical identity metadata, independent of native provenance or admission authority."""

import re
from collections.abc import Callable

_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


def require_lower_sha256(value: object, refusal: Callable[[str], Exception], message: str) -> str:
    """Require exact lowercase digest text with the caller's unchanged typed refusal."""

    if type(value) is not str or _LOWER_SHA256.fullmatch(value) is None:
        raise refusal(message)
    return value


def require_parameter_artifact_identity(
    byte_count: object,
    digests: tuple[object, object, object],
    messages: tuple[str, str, str, str],
) -> None:
    """Validate TensorPack's u64 extent then three digests in the native retained field order."""

    if type(byte_count) is not int or not 0 < byte_count <= (1 << 64) - 1:
        raise ValueError(messages[0])
    for value, message in zip(digests, messages[1:], strict=True):
        require_lower_sha256(value, ValueError, message)
