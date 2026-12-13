"""Exact fp32 optimizer-route test words shared by arithmetic discriminators."""

import struct
from typing import cast

import numpy as np


def float32_from_bits(bits: int) -> np.float32:
    """Interpret one exact test word without a decimal conversion."""

    return cast(np.float32, np.asarray((bits,), dtype=np.uint32).view(np.float32)[0])


def float32_bits(value: np.float32) -> int:
    """Return the exact binary32 word at a test-only observation boundary."""

    return int(struct.unpack("<I", struct.pack("<f", float(value)))[0])
