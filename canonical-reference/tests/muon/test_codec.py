"""Small exact codec vectors, neuron-local blocks and independent stored-byte controls."""

from typing import Any, cast

import numpy as np
import pytest

from kamerton_canonical.configuration import GraphParameterRole
from kamerton_canonical.optimizer.muon.codebook import MUON_ZERO_CODE, muon_codebook
from kamerton_canonical.optimizer.muon.codec import (
    MuonMomentumEncoding,
    authenticate_muon_momentum,
    decode_muon_momentum,
    encode_muon_momentum,
)
from kamerton_canonical.optimizer.ports import OptimizerError

_UP: GraphParameterRole = "block_up_projection_weight"


def test_should_bind_all_linear_words_when_codebook_is_materialized() -> None:
    # Given: The specified exact ratio for every valid byte code.
    expected = np.asarray([(code - 127) / 127 for code in range(255)], dtype=np.float32)
    # When: The separately retained specified table is authenticated and loaded.
    observed = muon_codebook()
    # Then: All words, including positive zero, equal the mathematical ratio materialization.
    assert observed.tobytes() == expected.tobytes()
    assert observed.view(np.uint32)[127] == 0
    assert not observed.flags.writeable


def test_should_use_integer_ties_to_even_when_scaled_quotients_are_half_integers() -> None:
    # Given: A scale127 block with exact signed half-integer peer values.
    values = np.asarray([[127.0, -127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5]], dtype=np.float32)
    # When: Exact quotient R32 then product R32 precedes integer ties-to-even.
    encoded = encode_muon_momentum(values, _UP)
    # Then: Ties choose even integers, not a table-nearest approximation or stochastic rule.
    assert encoded.moment_code.tolist() == [[254, 0, 127, 129, 129, 127, 125, 125]]
    assert encoded.moment_scale.tolist() == [[127.0]]


@pytest.mark.parametrize(
    "extent,scale_count",
    [
        pytest.param(255, 1, id="short"),
        pytest.param(256, 1, id="exact"),
        pytest.param(257, 2, id="tail"),
    ],
)
@pytest.mark.parametrize(
    "role",
    [
        pytest.param("block_up_projection_weight", id="up-row"),
        pytest.param("block_gate_projection_weight", id="gate-row"),
        pytest.param("block_down_projection_weight", id="down-column"),
    ],
)
def test_should_keep_neuronal_scales_independent_when_slice_crosses_block_boundary(
    extent: int, scale_count: int, role: GraphParameterRole
) -> None:
    # Given: Two neurons with different absmax values, without a4096element threshold.
    rows = np.vstack((np.ones(extent, dtype=np.float32), np.full(extent, 2.0, dtype=np.float32)))
    values = rows.transpose() if role == "block_down_projection_weight" else rows
    # When: Each D-element slice is blocked independently in its original matrix orientation.
    encoded = encode_muon_momentum(values, role)
    decoded = decode_muon_momentum(encoded)
    # Then: All shapes/scales/values follow row or column membership, including the short tail.
    assert encoded.moment_scale.shape == (
        (scale_count, 2) if role == "block_down_projection_weight" else (2, scale_count)
    )
    assert encoded.moment_scale.tolist() == (
        [[1.0, 2.0]] * scale_count
        if role == "block_down_projection_weight"
        else [[1.0] * scale_count, [2.0] * scale_count]
    )
    assert decoded.tobytes() == np.ascontiguousarray(values).tobytes()


def test_should_preserve_valid_stored_bytes_when_decode_reencode_is_not_fixed() -> None:
    # Given: A valid subnormal-scale block whose peer decodes below the smallest fp32 value.
    encoded = MuonMomentumEncoding(
        parameter_role=_UP,
        moment_code=np.asarray([[0, 126, 254]], dtype=np.uint8),
        moment_scale=np.asarray([[1]], dtype=np.uint32).view(np.float32),
    )
    original = encoded.moment_code.tobytes(), encoded.moment_scale.tobytes()
    # When: Decoding is followed by a separately requested re-encode, not a loader normalization.
    decoded = decode_muon_momentum(encoded)
    next_encoded = encode_muon_momentum(decoded, _UP)
    # Then: Stored input survives even though the decoded-zero peer re-encodes to127.
    assert encoded.moment_code[0, 1] == MUON_ZERO_CODE - 1
    assert next_encoded.moment_code[0, 1] == MUON_ZERO_CODE
    assert (encoded.moment_code.tobytes(), encoded.moment_scale.tobytes()) == original


def test_should_preserve_frozen_bytes_when_another_neuron_is_encoded() -> None:
    # Given: One frozen valid non-fixed-point block and one independently active neuron.
    previous = MuonMomentumEncoding(
        parameter_role=_UP,
        moment_code=np.asarray([[0, 126, 254], [0, 127, 254]], dtype=np.uint8),
        moment_scale=np.asarray([[1], [0x3F800000]], dtype=np.uint32).view(np.float32),
    )
    logical = decode_muon_momentum(previous).copy()
    expected_active_scale = 2.0
    logical[1] *= np.float32(expected_active_scale)
    active = np.asarray([[False] * 3, [True] * 3], dtype=np.bool_)
    # When: Only the active neuron's newly formed momentum is encoded.
    encoded = encode_muon_momentum(logical, _UP, previous=previous, active=active)
    # Then: Frozen code126 and the exact scale survive without a decode/re-encode pass.
    assert encoded.moment_code[0].tobytes() == previous.moment_code[0].tobytes()
    assert encoded.moment_scale[0].tobytes() == previous.moment_scale[0].tobytes()
    assert encoded.moment_scale[1, 0] == expected_active_scale


@pytest.mark.parametrize(
    "codes,scale,message",
    [
        pytest.param([0, 255], 1.0, "reserved", id="reserved255"),
        pytest.param([127, 127], 1.0, "endpoint", id="missing-endpoint"),
        pytest.param([0, 127], 0.0, "canonical", id="noncanonical-zero"),
        pytest.param([0, 254], -0.0, "nonnegative", id="negative-zero-scale"),
    ],
)
def test_should_reject_without_mutation_when_stored_block_is_invalid(
    codes: list[int], scale: float, message: str
) -> None:
    # Given: Adjacent invalid code/scale data with caller-owned arrays.
    values = np.asarray([codes], dtype=np.uint8)
    scales = np.asarray([[scale]], dtype=np.float32)
    original = values.tobytes(), scales.tobytes()
    # When: Representation authentication runs before any payload can be admitted.
    with pytest.raises(OptimizerError, match=message):
        MuonMomentumEncoding(parameter_role=_UP, moment_code=values, moment_scale=scales)
    # Then: Neither byte array has changed on refusal.
    assert (values.tobytes(), scales.tobytes()) == original


@pytest.mark.parametrize(
    ("case", "pattern"),
    (
        pytest.param("non-uint8-codes", "uint8 tensor", id="non-uint8-codes"),
        pytest.param("wrong-encoding-type", "exact encoding type", id="wrong-encoding-type"),
        pytest.param("incomplete-encoding", "complete encoding", id="incomplete-encoding"),
        pytest.param("non-fp32-values", "finite binary32", id="non-fp32-values"),
        pytest.param("previous-layout", "previous momentum layout", id="previous-layout"),
        pytest.param("bad-active-mask", "active mask differs", id="bad-active-mask"),
        pytest.param("frozen-without-prior", "requires prior stored bytes", id="frozen-no-prior"),
        pytest.param("partial-cohort", "complete cohort selection", id="partial-cohort"),
    ),
)
def test_should_refuse_invalid_muon_codec_operands_when_encoding_or_authenticating(
    case: str, pattern: str
) -> None:
    # Given: a valid baseline Muon momentum tensor and one contract-violating operand.
    valid_values = np.asarray([[1.0, -1.0], [2.0, -2.0]], dtype=np.float32)
    valid_encoded = encode_muon_momentum(valid_values, _UP)
    # When: representation authentication or encoding inspects the invalid operand.
    with pytest.raises(OptimizerError, match=pattern):
        # Then: each structural or cohort-boundary violation fails closed.
        if case == "non-uint8-codes":
            MuonMomentumEncoding(
                parameter_role=_UP,
                moment_code=cast(Any, np.zeros((1, 2), dtype=np.int16)),
                moment_scale=np.zeros((1, 1), dtype=np.float32),
            )
        elif case == "wrong-encoding-type":
            authenticate_muon_momentum(object())
        elif case == "incomplete-encoding":
            authenticate_muon_momentum(object.__new__(MuonMomentumEncoding))
        elif case == "non-fp32-values":
            encode_muon_momentum(cast(Any, np.ones((1, 2), dtype=np.float64)), _UP)
        elif case == "previous-layout":
            encode_muon_momentum(np.ones((1, 2), dtype=np.float32), _UP, previous=valid_encoded)
        elif case == "bad-active-mask":
            encode_muon_momentum(
                valid_values, _UP, active=cast(Any, np.ones((2, 2), dtype=np.int32))
            )
        elif case == "frozen-without-prior":
            encode_muon_momentum(
                valid_values,
                _UP,
                active=np.asarray([[False, False], [True, True]], dtype=np.bool_),
            )
        else:
            encode_muon_momentum(
                valid_values,
                _UP,
                previous=valid_encoded,
                active=np.asarray([[True, False], [True, True]], dtype=np.bool_),
            )
