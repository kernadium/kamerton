"""Authenticated optimizer-state state payload identity."""

from std.collections import (
    List,
)
from kamerton_mojo.cryptography.sha256 import (
    _sha256_hex,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)


def _hash(bytes: List[UInt8]) raises OptimizerStateError -> String:
    try:
        return _sha256_hex(bytes)
    except _:
        raise OptimizerStateError.allocation_failed
