"""New Muon primitives and q8 stores remain RNE under hostile ambient controls."""

import ctypes
import struct

import numpy as np
import pytest

from kamerton_canonical.configuration import GraphParameterRole
from kamerton_canonical.optimizer.muon import arithmetic
from kamerton_canonical.optimizer.muon.codec import (
    MuonMomentumEncoding,
    decode_muon_momentum,
    encode_muon_momentum,
)

_UP: GraphParameterRole = "block_up_projection_weight"


@pytest.mark.parametrize(
    "rounding_mode",
    [
        pytest.param(0x0400, id="downward"),
        pytest.param(0x0800, id="upward"),
        pytest.param(0x0C00, id="toward-zero"),
    ],
)
def test_should_keep_exact_words_when_host_rounding_and_numpy_traps_differ(
    rounding_mode: int,
) -> None:
    # Given: A hostile host rounding mode, with every NumPy floating-point warning trapped.
    library = ctypes.CDLL(None)
    library.fegetround.restype = ctypes.c_int
    library.fesetround.argtypes = [ctypes.c_int]
    library.fesetround.restype = ctypes.c_int
    prior_rounding = int(library.fegetround())
    prior_errors = np.seterr(all="raise")
    values = np.asarray([[127.0, -127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5]], dtype=np.float32)
    stored = MuonMomentumEncoding(
        parameter_role=_UP,
        moment_code=np.asarray([[0, 126, 127, 254]], dtype=np.uint8),
        moment_scale=np.asarray([[1]], dtype=np.uint32).view(np.float32),
    )
    try:
        assert library.fesetround(rounding_mode) == 0
        # When: Exact integer/pinned-precision primitives and real stored-byte codec paths run.
        results = (
            arithmetic.add(1.0, 2.0**-24),
            arithmetic.divide(1.0, 10.0),
            arithmetic.square_root(2.0),
        )
        encoded = encode_muon_momentum(values, _UP)
        decoded = decode_muon_momentum(stored)
    finally:
        np.seterr(**prior_errors)
        assert library.fesetround(prior_rounding) == 0
    # Then: Midpoint, quotient, sqrt, signed-subnormal and canonical-zero words are unchanged.
    assert [struct.unpack("<I", struct.pack("<f", value))[0] for value in results] == [
        0x3F800000,
        0x3DCCCCCD,
        0x3FB504F3,
    ]
    assert encoded.moment_code.tolist() == [[254, 0, 127, 129, 129, 127, 125, 125]]
    assert decoded.view(np.uint32).tolist() == [[0x80000001, 0x80000000, 0, 1]]
