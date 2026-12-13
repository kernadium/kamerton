"""Zero-free unsigned table, true zero-scale blocks, and exact decode controls."""

import hashlib

import numpy as np
import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.state_persistence.codec import (
    UNSIGNED_SECOND_MOMENT_CODEBOOK,
    BlockwiseMomentEncoding,
    decode_moment,
    encode_second_moment,
    verify_codebook,
)

_POSITIVE_MINIMUM_BITS = 0x336C_3924


class WhenTheUnsignedTableHasAPositiveMinimum:
    def should_change_only_the_original_zero_word(self) -> None:
        # Given: the independently authenticated retained unsigned construction payload
        provenance = UNSIGNED_SECOND_MOMENT_CODEBOOK.copy()
        provenance.view(np.uint32)[0] = np.uint32(0)

        # When: only the original zero word is restored for provenance comparison
        digest = hashlib.sha256(provenance.astype("<f4").tobytes()).hexdigest()

        # Then: the other 255 words are byte-identical and the active table is zero-free
        assert digest == "305f002cc11278fb769d13b25b9fd0c7c83c8402c40a878fe086f4039fde6398"
        assert int(UNSIGNED_SECOND_MOMENT_CODEBOOK.view(np.uint32)[0]) == _POSITIVE_MINIMUM_BITS
        assert bool(np.greater(UNSIGNED_SECOND_MOMENT_CODEBOOK, np.float32(0.0)).all())

    def should_refuse_a_table_with_a_zero_entry(self) -> None:
        # Given: a zero word in an otherwise exact unsigned table
        corrupted = UNSIGNED_SECOND_MOMENT_CODEBOOK.copy()
        corrupted[0] = np.float32(0.0)

        # When: codebook authentication inspects the zero entry.
        # Then: it refuses before the codec can use it.
        with pytest.raises(CanonicalReferenceError, match="entries must be positive"):
            verify_codebook(corrupted, "unsigned_second_moment")

    @pytest.mark.parametrize(
        ("value_bits", "expected_code"),
        ((0x0000_0000, 0), (0x336C_3924, 0), (0x344C_02CE, 0), (0x344C_02CF, 1)),
        ids=("logical-zero", "table-minimum", "below-boundary", "above-boundary"),
    )
    def should_keep_generic_nearest_selection(self, value_bits: int, expected_code: int) -> None:
        # Given: representable values bracketing the exact code-0/code-1 boundary
        values = np.asarray([value_bits, 0x3F80_0000], dtype=np.uint32).view(np.float32)

        # When: the endpoint fixes scale one and ordinary nearest selection encodes
        encoded = encode_second_moment(values)

        # Then: no special positive-value floor changes the nearest-code result
        assert encoded.moment_code.tolist() == [expected_code, 255]


class WhenZeroAndPositiveScalesAreEncoded:
    @pytest.mark.parametrize(
        ("scale_bits", "expected_zero_bits"),
        (
            (0x0000_0000, 0x0000_0000),
            (0x3300_0000, 0x26EC_3924),
            (0x336C_3924, 0x2759_F967),
            (0x3F80_0000, 0x336C_3924),
            (0x0080_0000, 0x0000_0000),
            (0x0000_0001, 0x0000_0000),
        ),
        ids=("zero-block", "below-table-minimum", "at-table-minimum", "unit", "normal", "tiny"),
    )
    def should_decide_zero_blocks_from_scale_not_table(
        self, scale_bits: int, expected_zero_bits: int
    ) -> None:
        # Given: a logical zero sharing a block with the selected absmax
        values = np.asarray([0, scale_bits], dtype=np.uint32).view(np.float32)

        # When: actual producer and one-R32 consumer traverse the block
        encoded = encode_second_moment(values)
        decoded = decode_moment(encoded)

        # Then: only zero scale denotes a zero block; positive decode may still underflow
        assert encoded.moment_scale.view(np.uint32).tolist() == [scale_bits]
        assert encoded.moment_code.tolist() == ([0, 0] if scale_bits == 0 else [0, 255])
        assert decoded.view(np.uint32).tolist() == [expected_zero_bits, scale_bits]

    def should_preserve_the_smallest_normal_scale_underflow_answers(self) -> None:
        # Given: an authenticated positive-scale block with code 0, code 1, and an endpoint
        encoding = BlockwiseMomentEncoding(
            kind="unsigned_second_moment",
            moment_code=np.asarray([0, 1, 255], dtype=np.uint8),
            moment_scale=np.asarray([0x0080_0000], dtype=np.uint32).view(np.float32),
        )

        # When: one prescribed R32 multiplication decodes each entry
        decoded = decode_moment(encoding)

        # Then: table positivity is not a promise of decoded positivity
        assert decoded.view(np.uint32).tolist() == [0, 3, 0x0080_0000]
