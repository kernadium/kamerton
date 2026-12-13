"""Known answers and exhaustive controls for direct bfloat16 store rounding."""

import struct
from collections.abc import Callable
from typing import cast

import pytest

import kamerton_canonical.data_type as data_type_module
from kamerton_canonical.data_type.bfloat16 import (
    _bfloat16_bits_from_float64_ties_odd,
    _encode_bfloat16_bits_from_float64,
    _round_unsigned_right,
    bfloat16_bits_from_float64,
    float64_from_bfloat16_bits,
)
from tests.bfloat16_rounding_cases import BINARY64_TO_BFLOAT16_CASES

_CANONICAL_NAN = 0x7FC0
_BFLOAT16_INFINITY = 0x7F80
_BFLOAT16_FRACTION = 0x007F
_BFLOAT16_ONE_RNE = 0x3F80
_BFLOAT16_ONE_TIES_ODD = 0x3F81


def _binary64_bits(value: float) -> int:
    return cast(int, struct.unpack("<Q", struct.pack("<d", value))[0])


def _round_to_binary32(value: float) -> float:
    return cast(float, struct.unpack("<f", struct.pack("<f", value))[0])


def _is_bfloat16_nan(bits: int) -> bool:
    return bits & _BFLOAT16_INFINITY == _BFLOAT16_INFINITY and bits & _BFLOAT16_FRACTION != 0


class WhenEveryBfloat16PatternIsDecodedAndReencoded:
    def should_reach_its_canonical_idempotent_pattern(self) -> None:
        # Given: the complete unsigned 16-bit bfloat16 storage domain
        patterns = range(1 << 16)

        # When: every pattern is decoded, reencoded, and repeated once
        first_pass = tuple(
            bfloat16_bits_from_float64(float64_from_bfloat16_bits(pattern)) for pattern in patterns
        )
        second_pass = tuple(
            bfloat16_bits_from_float64(float64_from_bfloat16_bits(pattern))
            for pattern in first_pass
        )

        # Then: finite values and infinities are exact while every NaN reaches one stable encoding
        expected = tuple(
            _CANONICAL_NAN if _is_bfloat16_nan(pattern) else pattern for pattern in range(1 << 16)
        )
        assert first_pass == expected
        assert second_pass == expected


class WhenABinary64ValueIsAtOrBesideABfloat16Halfway:
    @pytest.mark.parametrize(
        ("source_hex", "expected_bits"),
        BINARY64_TO_BFLOAT16_CASES,
        ids=(
            "below-halfway",
            "halfway-even-lower",
            "above-halfway",
            "halfway-odd-lower",
            "negative-halfway-even",
            "negative-halfway-odd",
            "zero-subnormal-halfway",
            "negative-zero-halfway",
            "above-subnormal-halfway",
            "below-subnormal-halfway",
            "normal-carry",
            "finite-overflow-halfway",
            "finite-overflow-exponent",
        ),
    )
    def should_apply_round_to_nearest_ties_to_even_once(
        self, source_hex: str, expected_bits: int
    ) -> None:
        # Given: an exact binary64 value at or immediately beside a bfloat16 midpoint
        source = float.fromhex(source_hex)

        # When: the store codec rounds the binary64 payload directly
        observed = bfloat16_bits_from_float64(source)

        # Then: midpoint parity, subnormal sign, and finite overflow follow bfloat16 RNE
        assert observed == expected_bits

    @pytest.mark.parametrize(
        ("source_hex", "expected_ties_odd_bits", "flips_from_rne"),
        (
            ("0x1.00fffffffffffp+0", 0x3F80, False),
            ("0x1.0100000000000p+0", 0x3F81, True),
            ("0x1.0100000000001p+0", 0x3F81, False),
            ("0x1.0300000000000p+0", 0x3F81, True),
            ("-0x1.0100000000000p+0", 0xBF81, True),
            ("-0x1.0300000000000p+0", 0xBF81, True),
            ("0x1.0000000000000p-134", 0x0001, True),
            ("-0x1.0000000000000p-134", 0x8001, True),
            ("0x1.0000000000001p-134", 0x0001, False),
            ("0x1.0000000000000p-135", 0x0000, False),
            ("0x1.fe00000000000p-127", 0x007F, True),
            ("0x1.fffffffffffffp+0", 0x4000, False),
            ("0x1.ff00000000000p+127", 0x7F7F, True),
            ("0x1.0000000000000p+128", 0x7F80, False),
        ),
        ids=(
            "below-halfway",
            "halfway-even-lower",
            "above-halfway",
            "halfway-odd-lower",
            "negative-halfway-even",
            "negative-halfway-odd",
            "zero-subnormal-halfway",
            "negative-zero-halfway",
            "above-subnormal-halfway",
            "below-subnormal-halfway",
            "subnormal-to-normal-halfway",
            "normal-carry",
            "finite-overflow-halfway",
            "finite-overflow-exponent",
        ),
    )
    def should_flip_only_exact_halfway_ties_when_ties_to_odd_is_selected(
        self, source_hex: str, expected_ties_odd_bits: int, flips_from_rne: bool
    ) -> None:
        # Given: an exact binary64 value at or beside a bfloat16 midpoint
        source = float.fromhex(source_hex)

        # When: both default RNE and TOL-001 variant T ties-to-odd encoders run
        rne_bits = bfloat16_bits_from_float64(source)
        odd_bits = _bfloat16_bits_from_float64_ties_odd(source)

        # Then: exact halfway ties flip to the opposite neighbor while non-ties stay identical
        assert odd_bits == expected_ties_odd_bits
        assert (odd_bits != rne_bits) is flips_from_rne
        if flips_from_rne:
            assert abs(odd_bits - rne_bits) == 1


class WhenBinary32WouldEraseTheSideOfABfloat16Midpoint:
    @pytest.mark.parametrize(
        ("source_binary64_bits", "direct_bits", "double_rounded_bits"),
        (
            pytest.param(
                0x3FF0_1000_0800_0000,
                0x3F81,
                0x3F80,
                id="above-even-midpoint",
            ),
            pytest.param(
                0x3FF0_2FFF_F800_0000,
                0x3F81,
                0x3F82,
                id="below-odd-midpoint",
            ),
            pytest.param(
                0x3790_0008_0000_0000,
                0x0001,
                0x0000,
                id="above-zero-subnormal-midpoint",
            ),
        ),
    )
    def should_round_from_binary64_without_a_binary32_intermediate(
        self,
        source_binary64_bits: int,
        direct_bits: int,
        double_rounded_bits: int,
    ) -> None:
        # Given: an exact binary64 payload lies beside a midpoint but binary32 erases that side
        source = cast(
            float,
            struct.unpack("<d", struct.pack("<Q", source_binary64_bits))[0],
        )
        binary32_intermediate = _round_to_binary32(source)

        # When: direct and deliberately double-rounded routes are evaluated
        observed_direct = bfloat16_bits_from_float64(source)
        observed_double = bfloat16_bits_from_float64(binary32_intermediate)

        # Then: only the direct route retains the correct side of the midpoint
        assert observed_direct == direct_bits
        assert observed_double == double_rounded_bits
        assert observed_direct != observed_double


class WhenSpecialValuesAreConverted:
    @pytest.mark.parametrize(
        ("source_bits", "expected_bfloat16_bits", "expected_decoded_bits"),
        (
            pytest.param(0x0000_0000_0000_0000, 0x0000, 0x0000_0000_0000_0000, id="zero"),
            pytest.param(
                0x8000_0000_0000_0000,
                0x8000,
                0x8000_0000_0000_0000,
                id="negative-zero",
            ),
            pytest.param(
                0x7FF0_0000_0000_0000,
                0x7F80,
                0x7FF0_0000_0000_0000,
                id="infinity",
            ),
            pytest.param(
                0xFFF0_0000_0000_0000,
                0xFF80,
                0xFFF0_0000_0000_0000,
                id="negative-infinity",
            ),
            pytest.param(
                0x7FF0_0000_0000_0001,
                _CANONICAL_NAN,
                0x7FF8_0000_0000_0000,
                id="signaling-nan",
            ),
            pytest.param(
                0xFFF8_DEAD_BEEF_0000,
                _CANONICAL_NAN,
                0x7FF8_0000_0000_0000,
                id="negative-payload-nan",
            ),
        ),
    )
    def should_preserve_signed_non_nan_values_and_canonicalize_nan(
        self,
        source_bits: int,
        expected_bfloat16_bits: int,
        expected_decoded_bits: int,
    ) -> None:
        # Given: one exact binary64 zero, infinity, or NaN payload
        source = cast(float, struct.unpack("<d", struct.pack("<Q", source_bits))[0])

        # When: it is encoded and decoded through the bfloat16 storage contract
        encoded = bfloat16_bits_from_float64(source)
        decoded = float64_from_bfloat16_bits(encoded)

        # Then: zeros and infinities preserve sign while NaN sign and payload are not authority
        assert encoded == expected_bfloat16_bits
        assert _bfloat16_bits_from_float64_ties_odd(source) == expected_bfloat16_bits
        assert _binary64_bits(decoded) == expected_decoded_bits


class WhenTheCodecReceivesAnInvalidRepresentation:
    @pytest.mark.parametrize(
        "bfloat16_bits",
        (
            pytest.param(-1, id="negative"),
            pytest.param(1 << 16, id="above-u16"),
            pytest.param(True, id="boolean"),
            pytest.param(cast(int, "0"), id="wrong-type"),
        ),
    )
    def should_refuse_before_decoding(self, bfloat16_bits: int) -> None:
        # Given: a value outside the exact unsigned 16-bit representation domain

        # When: the decoder validates the representation
        # Then: it refuses before constructing a floating-point value
        with pytest.raises((TypeError, ValueError), match="bfloat16_bits"):
            float64_from_bfloat16_bits(bfloat16_bits)

    def should_refuse_a_non_binary64_input_before_encoding(self) -> None:
        # Given: a textual value would require an implicit conversion outside the codec
        value = cast(float, "1.0")

        # When: the encoder validates the source representation
        # Then: it refuses instead of silently parsing or narrowing the value
        with pytest.raises(TypeError, match="binary64 float"):
            bfloat16_bits_from_float64(value)
        with pytest.raises(TypeError, match="binary64 float"):
            _bfloat16_bits_from_float64_ties_odd(value)

    def should_keep_public_scalar_entry_single_argument_and_private_variant_unexported(
        self,
    ) -> None:
        # Given: the exact normal bfloat16 midpoint 1 + 1/256 beside the public data_type surface
        midpoint = 1.0 + 1.0 / 256.0
        public_encoder = cast(Callable[..., int], data_type_module.bfloat16_bits_from_float64)

        # When: the midpoint is rounded through the public canonical entry and the private variant
        canonical_bits = data_type_module.bfloat16_bits_from_float64(midpoint)
        ties_odd_bits = _bfloat16_bits_from_float64_ties_odd(midpoint)

        # Then: the public entry stays strictly single-argument RNE, private helpers stay
        # unexported, and internal helpers refuse non-boolean tie_to_odd values.
        assert canonical_bits == _BFLOAT16_ONE_RNE
        assert ties_odd_bits == _BFLOAT16_ONE_TIES_ODD
        assert "bfloat16_bits_from_float64_ties_odd" not in data_type_module.__all__
        assert "_bfloat16_bits_from_float64_ties_odd" not in data_type_module.__all__
        assert "_store_float_tensor_bf16_ties_odd" not in data_type_module.__all__
        assert not hasattr(data_type_module, "bfloat16_bits_from_float64_ties_odd")
        assert not hasattr(data_type_module, "_bfloat16_bits_from_float64_ties_odd")
        assert not hasattr(data_type_module, "_store_float_tensor_bf16_ties_odd")
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            public_encoder(midpoint, tie_to_odd=True)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            public_encoder(midpoint, tie_to_odd="false")
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            public_encoder(midpoint, tie_to_odd=1)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            public_encoder(midpoint, tie_to_odd=None)
        with pytest.raises(TypeError, match="positional argument"):
            public_encoder(midpoint, True)
        with pytest.raises(TypeError, match="tie_to_odd must be boolean"):
            _encode_bfloat16_bits_from_float64(midpoint, tie_to_odd=cast(bool, "false"))
        with pytest.raises(TypeError, match="tie_to_odd must be boolean"):
            _encode_bfloat16_bits_from_float64(midpoint, tie_to_odd=cast(bool, 1))
        with pytest.raises(TypeError, match="tie_to_odd must be boolean"):
            _encode_bfloat16_bits_from_float64(midpoint, tie_to_odd=cast(bool, None))
        with pytest.raises(TypeError, match="tie_to_odd must be boolean"):
            _round_unsigned_right(1 << 45, 45, tie_to_odd=cast(bool, "false"))
        with pytest.raises(TypeError, match="tie_to_odd must be boolean"):
            _round_unsigned_right(1 << 45, 45, tie_to_odd=cast(bool, 1))
        with pytest.raises(TypeError, match="tie_to_odd must be boolean"):
            _round_unsigned_right(1 << 45, 45, tie_to_odd=cast(bool, None))
