"""Retain the nominal evidence-carrier types inside this diagnostic only."""

from typing import NewType

from ..jsonio import BenchmarkError, require_sha256
from .errors import ConfigurationError

# contract: uint64 evidence/count domain shared by these standalone diagnostic readers.
MAXIMUM_UNSIGNED_64 = (1 << 64) - 1


def require_digest(value: str, label: str) -> None:
    """Reuse the harness grammar while preserving this diagnostic error boundary."""
    try:
        require_sha256(value, label, error_code="BENCH_HARDWARE_IDENTITY")
    except BenchmarkError as error:
        raise ConfigurationError(str(error)) from error


ByteCount = NewType("ByteCount", int)
Sha256Digest = NewType("Sha256Digest", str)
