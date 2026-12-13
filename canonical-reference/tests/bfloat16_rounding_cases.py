"""Frozen bit patterns for checking independent binary64-to-bfloat16 stores."""

from __future__ import annotations

BINARY64_TO_BFLOAT16_CASES: tuple[tuple[str, int], ...] = (
    ("0x1.00fffffffffffp+0", 0x3F80),
    ("0x1.0100000000000p+0", 0x3F80),
    ("0x1.0100000000001p+0", 0x3F81),
    ("0x1.0300000000000p+0", 0x3F82),
    ("-0x1.0100000000000p+0", 0xBF80),
    ("-0x1.0300000000000p+0", 0xBF82),
    ("0x1.0000000000000p-134", 0x0000),
    ("-0x1.0000000000000p-134", 0x8000),
    ("0x1.0000000000001p-134", 0x0001),
    ("0x1.0000000000000p-135", 0x0000),
    ("0x1.fffffffffffffp+0", 0x4000),
    ("0x1.ff00000000000p+127", 0x7F80),
    ("0x1.0000000000000p+128", 0x7F80),
)
