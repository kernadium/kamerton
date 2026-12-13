"""Torch-free framing for exact lifecycle witness identities."""

import hashlib
from collections.abc import Iterable


def framed_digest(domain: str, values: Iterable[str | bytes]) -> str:
    digest = hashlib.sha256()
    for value in (domain, *values):
        payload = value.encode("utf-8") if isinstance(value, str) else value
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def stored_array_identity(name: str, dtype: str, shape: tuple[int, ...], payload: bytes) -> str:
    """Bind one exact little-endian witness array and its stored metadata."""
    return framed_digest("kamerton-first-witness-array-v1", (name, dtype, repr(shape), payload))
