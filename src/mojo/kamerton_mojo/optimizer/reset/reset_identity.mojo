"""Canonical reset seed identity text."""

from std.collections import (
    List,
)
from kamerton_mojo.cryptography import _u64_hex_identity


def _append_text(mut target: List[UInt8], value: String):
    target.extend(value.as_bytes())


def _parameter_seed_identity(value: UInt64) -> String:
    return _u64_hex_identity(value)
