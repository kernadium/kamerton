"""Independent literal Q8 format answers, never canonical numerical helper results."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from witnesses.pytorch_lifecycle.pytorch_lifecycle_codec import (
    Q8Moment,
    codebook,
    decode_moment,
    encode_moment,
)
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import StoredArray

_NEGATIVE_ENDPOINT = -0.992968738079071
_POSITIVE_UNSIGNED_MINIMUM_BITS = 0x336C3924


@pytest.fixture(autouse=True)
def bounded_cpu_threads() -> None:
    torch.set_num_threads(1)


class WhenTheIndependentCodecPreservesTheSpecifiedFormat:
    def should_distinguish_zero_scale_from_positive_scale_unsigned_code_zero(self) -> None:
        # Given: the approved positive table minimum and a mixed scale-one second moment.
        table = codebook(second=True)
        minimum_bits = np.asarray([table[0].item()], dtype="<f4").view("<u4").item()
        assert minimum_bits == _POSITIVE_UNSIGNED_MINIMUM_BITS
        # When: ordinary nearest encoding sees zero beside an endpoint, or an all-zero block.
        mixed = encode_moment("moment", torch.tensor([0.0, 1.0], dtype=torch.float64), second=True)
        zero = encode_moment("moment", torch.zeros(2, dtype=torch.float64), second=True)
        # Then: code zero is a positive decoded prior only when the block scale is positive.
        assert mixed.codes.payload == bytes((0, 255))
        assert decode_moment(mixed)[0].item() == table[0].item()
        assert zero.codes.payload == bytes(2) and zero.scales.payload == bytes(4)
        assert torch.equal(decode_moment(zero), torch.zeros(2, dtype=torch.float64))

    @pytest.mark.parametrize("second", (False, True), ids=("signed", "unsigned"))
    def should_match_the_retained_scale_one_codes(self, second: bool) -> None:
        # Given: the exact protected scale-one input/code facts, not generated expectations
        values = (
            (0.0, 1e-8, 1e-6, 1e-4, 0.01, 0.1, 0.5, 1.0)
            if second
            else (-1.0, -0.5, -0.1, -0.01, -1e-4, -0.0, 0.0, 1e-4, 0.01, 0.1, 0.5, 1.0)
        )
        expected = (
            (0, 0, 2, 14, 62, 126, 183, 255)
            if second
            else (0, 35, 64, 96, 120, 127, 127, 134, 158, 190, 219, 255)
        )
        supplied = torch.tensor(values, dtype=torch.float32).to(torch.float64)

        # When: independent absmax/R32-quotient/lower-code selection encodes the input
        encoded = encode_moment("moment", supplied, second=second)

        # Then: exact codes and scale close the format KAT
        assert encoded.codes.payload == bytes(expected)
        assert encoded.scales.payload == np.asarray([1.0], dtype="<f4").tobytes()
        if not second:
            assert decode_moment(encoded)[0].item() == _NEGATIVE_ENDPOINT

    @pytest.mark.parametrize("size", (4095, 4096, 4097), ids=("below", "at", "partial"))
    @pytest.mark.parametrize("second", (False, True), ids=("signed", "unsigned"))
    def should_retain_canonical_zero_codes_and_partial_block_scales(
        self, size: int, second: bool
    ) -> None:
        # Given: a complete zero tensor around the selected eligibility boundary
        values = torch.zeros(size, dtype=torch.float64)

        # When: tensor-local 256-element blocks encode independently
        encoded = encode_moment("moment", values, second=second)

        # Then: every code and scale is the exact canonical zero, including the final block
        assert encoded.codes.payload == bytes([0 if second else 127]) * size
        assert encoded.scales.payload == bytes(4 * ((size + 255) // 256))
        assert not bool(torch.signbit(decode_moment(encoded)).any())

    def should_choose_the_lower_code_on_an_exact_normalized_distance_tie(self) -> None:
        # Given: a representable midpoint and a scale-one endpoint
        table = codebook(second=True)
        midpoint = (table[254] + table[255]) / 2
        assert midpoint.item() == midpoint.to(torch.float32).item()

        # When: exact binary64 distances from the R32 normalized input tie
        encoded = encode_moment("moment", torch.stack((midpoint, table[-1])), second=True)

        # Then: the lower numeric code wins, not nearest even or an arbitrary argmin
        assert encoded.codes.payload == bytes((254, 255))

    @pytest.mark.parametrize(
        "fault",
        ("wrong_codes", "negative_zero_scale", "missing_endpoint"),
        ids=("zero_codes", "negative_zero", "endpoint"),
    )
    def should_refuse_malformed_authenticated_storage(self, fault: str) -> None:
        # Given: a valid canonical zero encoding with one adjacent representation defect
        encoded = encode_moment("moment", torch.zeros(4, dtype=torch.float64), second=False)
        codes, scales = encoded.codes, encoded.scales
        if fault == "wrong_codes":
            codes = replace(codes, payload=bytes((0, 127, 127, 127)))
        elif fault == "negative_zero_scale":
            scales = replace(scales, payload=np.asarray([-0.0], dtype="<f4").tobytes())
        else:
            scales = replace(scales, payload=np.asarray([1.0], dtype="<f4").tobytes())

        # When: the first witness validates the stored representation before decode
        # Then: no lossy fixed-point validation or relaxed format law admits it
        with pytest.raises(ValueError):
            Q8Moment(codes, scales, False)

    def should_decode_subnormal_products_with_a_single_fp32_rne_store(self) -> None:
        # Given: the minimum positive fp32 scale and a legal signed negative endpoint
        encoding = Q8Moment(
            StoredArray("moment.moment_code", "uint8", (2,), bytes((0, 127))),
            StoredArray("moment.moment_scale", "fp32", (1,), bytes((1, 0, 0, 0))),
            False,
        )

        # When: the exact two-fp32 product is formed in binary64 then rounded once
        decoded = decode_moment(encoding).to(torch.float32).numpy()

        # Then: the negative minimum subnormal survives and the canonical zero stays positive
        assert decoded.view(np.uint32).tolist() == [0x80000001, 0]
