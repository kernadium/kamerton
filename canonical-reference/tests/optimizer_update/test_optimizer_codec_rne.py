"""Ambient-independent RNE controls for the persisted Hybrid-q8 codec."""

import ctypes
import subprocess
import sys

import numpy as np
import pytest

from kamerton_canonical.optimizer.state_persistence.codec import (
    BlockwiseMomentEncoding,
    decode_moment,
    encode_first_moment,
)
from tests.optimizer_update.test_optimizer_codec import (
    _SIGNED_PAYLOAD_SHA256,
    _UNSIGNED_PAYLOAD_SHA256,
)

_FE_DOWNWARD = 0x0400
_FE_UPWARD = 0x0800
_FE_TOWARD_ZERO = 0x0C00


class WhenTheMaximumFiniteScaleIsDecoded:
    def should_preserve_its_exact_endpoint_bits(self) -> None:
        # Given: the largest finite fp32 scale paired with the exact positive endpoint
        maximum = np.asarray([0x7F7F_FFFF], dtype=np.uint32).view(np.float32)
        encoded = BlockwiseMomentEncoding(
            kind="signed_first_moment",
            moment_code=np.asarray([255], dtype=np.uint8),
            moment_scale=maximum,
        )

        # When: exact integer RNE decodes the positive endpoint
        decoded = decode_moment(encoded)

        # Then: the endpoint bits remain exact without overflow
        assert decoded.view(np.uint32).tolist() == [0x7F7F_FFFF]


class WhenAmbientFloatingPointControlsDiffer:
    @pytest.mark.parametrize(
        "rounding_mode",
        (_FE_DOWNWARD, _FE_UPWARD, _FE_TOWARD_ZERO),
        ids=("downward", "upward", "toward-zero"),
    )
    def should_preserve_nonpower_and_subnormal_known_answers(self, rounding_mode: int) -> None:
        # Given: a non-RNE host mode plus NumPy traps for every floating-point warning
        libc = ctypes.CDLL(None)
        get_rounding = libc.fegetround
        set_rounding = libc.fesetround
        get_rounding.restype = ctypes.c_int
        set_rounding.argtypes = [ctypes.c_int]
        set_rounding.restype = ctypes.c_int
        prior_rounding = int(get_rounding())
        prior_errors = np.seterr(all="raise")

        # When: codec RNE executes under each non-RNE ambient control
        try:
            assert set_rounding(rounding_mode) == 0
            values = np.asarray([0xBDCA_A3D7, 0x3DCC_CCCD], dtype=np.uint32).view(np.float32)
            encoded = encode_first_moment(values)
            nonpower = BlockwiseMomentEncoding(
                kind="signed_first_moment",
                moment_code=np.asarray([1, 255], dtype=np.uint8),
                moment_scale=np.asarray([0x3DCC_CCCD], dtype=np.uint32).view(np.float32),
            )
            subnormal = BlockwiseMomentEncoding(
                kind="signed_first_moment",
                moment_code=np.asarray([120, 255], dtype=np.uint8),
                moment_scale=np.asarray([0x006C_E3EE], dtype=np.uint32).view(np.float32),
            )
            nonpower_bits = decode_moment(nonpower).view(np.uint32).tolist()
            subnormal_bits = decode_moment(subnormal).view(np.uint32).tolist()
        finally:
            np.seterr(**prior_errors)
            assert set_rounding(prior_rounding) == 0

        # Then: producer and decoder bits remain fixed rather than inheriting ambient controls
        assert encoded.moment_code.tolist() == [0, 255]
        assert encoded.moment_scale.view(np.uint32).tolist() == [0x3DCC_CCCD]
        assert nonpower_bits == [0xBDC8_7AE2, 0x3DCC_CCCD]
        assert subnormal_bits == [0x8000_0279, 0x006C_E3EE]

    @pytest.mark.parametrize(
        "rounding_mode",
        (_FE_DOWNWARD, _FE_UPWARD, _FE_TOWARD_ZERO),
        ids=("downward", "upward", "toward-zero"),
    )
    def should_reconstruct_authenticated_tables_when_imported(self, rounding_mode: int) -> None:
        # Given: a fresh interpreter that selects a non-RNE host mode before codec import
        script = "\n".join(
            (
                "import ctypes, hashlib, sys",
                "libc = ctypes.CDLL(None)",
                "assert libc.fesetround(int(sys.argv[1])) == 0",
                "from kamerton_canonical.optimizer.state_persistence.codec import "
                "SIGNED_FIRST_MOMENT_CODEBOOK, UNSIGNED_SECOND_MOMENT_CODEBOOK",
                "for table in (SIGNED_FIRST_MOMENT_CODEBOOK, UNSIGNED_SECOND_MOMENT_CODEBOOK):",
                "    print(hashlib.sha256(table.astype('<f4', copy=False).tobytes()).hexdigest())",
            )
        )

        # When: retained payload materialization and complete authentication run in that interpreter
        completed = subprocess.run(
            [sys.executable, "-c", script, str(rounding_mode)],
            check=False,
            capture_output=True,
            text=True,
        )

        # Then: import succeeds and both complete payload identities remain frozen
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.splitlines() == [
            _SIGNED_PAYLOAD_SHA256,
            _UNSIGNED_PAYLOAD_SHA256,
        ]
