"""Small independent conversion checks for witness-owned TensorPack materialization."""

import struct

import numpy as np
import pytest

from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from witnesses.pytorch_witnesses.pytorch_records import (
    WitnessRecordError,
    record_array,
    record_mapping,
)


class WhenWitnessRecordsAreMaterialized:
    def should_decode_bfloat16_bits_exactly_when_the_payload_contains_signed_values(self) -> None:
        # Given: raw bfloat16 codes for positive one, negative two, and negative zero
        record = TensorRecord(
            name="input",
            dtype=TensorDType.BF16,
            shape=(3,),
            payload=struct.pack("<HHH", 0x3F80, 0xC000, 0x8000),
        )

        # When: the witness independently widens each code to binary32
        observed = record_array(record)

        # Then: every widened bit pattern, including the sign of zero, is exact and immutable
        np.testing.assert_array_equal(
            observed.view(np.uint32),
            np.asarray([0x3F800000, 0xC0000000, 0x80000000], dtype=np.uint32),
        )
        assert not observed.flags.writeable

    def should_preserve_scalar_and_matrix_shapes_when_records_are_mapped(self) -> None:
        # Given: one binary64 scalar and one binary32 matrix in non-name order
        records = (
            TensorRecord(
                name="loss",
                dtype=TensorDType.FP64,
                shape=(),
                payload=struct.pack("<d", 0.25),
            ),
            TensorRecord(
                name="input",
                dtype=TensorDType.FP32,
                shape=(1, 2),
                payload=struct.pack("<ff", 1.0, -1.0),
            ),
        )

        # When: the witness materializes the complete name mapping
        observed = record_mapping(records)

        # Then: names and declared shapes survive without exposing writable views
        assert tuple(observed) == ("loss", "input")
        assert observed["loss"].shape == ()
        assert observed["input"].shape == (1, 2)
        with pytest.raises(ValueError, match="read-only"):
            observed["input"].fill(0.0)

    def should_refuse_when_a_valid_record_uses_an_unneeded_witness_dtype(self) -> None:
        # Given: a valid TensorPack record whose fp16 dtype is outside the current graph witness
        record = TensorRecord(
            name="input",
            dtype=TensorDType.FP16,
            shape=(1,),
            payload=struct.pack("<e", 1.0),
        )

        # When: the graph witness attempts to materialize that unsupported input surface
        # Then: the refusal does not reinterpret the payload as another dtype
        with pytest.raises(WitnessRecordError, match="does not consume FP16"):
            record_array(record)
