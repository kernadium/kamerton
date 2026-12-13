"""Known-answer and refusal tests for the persisted Hybrid-q8 moment codec."""

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.engine import ParameterSpec, parameter_specs
from kamerton_canonical.optimizer.state_persistence.codec import (
    SIGNED_FIRST_MOMENT_CODEBOOK,
    UNSIGNED_SECOND_MOMENT_CODEBOOK,
    decode_moment,
    encode_first_moment,
    encode_second_moment,
    is_q8_eligible,
)

type FloatTensor = np.ndarray[tuple[int, ...], np.dtype[np.float32]]
type TableIdentity = Literal["signed_first_moment", "unsigned_second_moment"]


def _spec_codebook_digests() -> dict[str, str]:
    path = Path(__file__).resolve().parents[3] / "spec/decisions/OPT-STATE-001.json"
    decision = json.loads(path.read_text(encoding="utf-8"))
    payloads = decision["normative_value"]["codec_format_layer_all_producers_and_consumers"][
        "codebook_payloads"
    ]
    return {
        key: str(payloads[key])
        for key in (
            "signed_first_moment_payload_sha256",
            "signed_first_moment_text_sha256",
            "unsigned_second_moment_payload_sha256",
            "unsigned_second_moment_text_sha256",
        )
    }


_CODEBOOK_DIGESTS = _spec_codebook_digests()
_SIGNED_PAYLOAD_SHA256 = _CODEBOOK_DIGESTS["signed_first_moment_payload_sha256"]
_SIGNED_TEXT_SHA256 = _CODEBOOK_DIGESTS["signed_first_moment_text_sha256"]
_UNSIGNED_PAYLOAD_SHA256 = _CODEBOOK_DIGESTS["unsigned_second_moment_payload_sha256"]
_UNSIGNED_TEXT_SHA256 = _CODEBOOK_DIGESTS["unsigned_second_moment_text_sha256"]
_Q8_THRESHOLD = 4096
_HALF_SCALE_ONE_CODE = 219
_UNIT_ENDPOINT_CODE = 255


def _payload_bytes(table: FloatTensor) -> bytes:
    return table.astype("<f4", copy=False).tobytes(order="C")


def _text_bytes(table: FloatTensor) -> bytes:
    return b"".join(
        f"{struct.unpack('<I', struct.pack('<f', float(value)))[0]:08x}\n".encode()
        for value in table
    )


def _graph(
    *,
    input_width: int = 1,
    model_width: int = 1,
    intermediate_width: int = 1,
    output_width: int = 1,
) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=input_width,
        model_width=model_width,
        intermediate_width=intermediate_width,
        block_count=1,
        output_width=output_width,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _parameter_spec(graph: ModelConfiguration, name: str) -> ParameterSpec:
    return next(spec for spec in parameter_specs(graph) if spec.name == name)


def _matrix_specs_for(element_count: int) -> tuple[ParameterSpec, ...]:
    model_width, paired_width = {4095: (63, 65), 4096: (64, 64), 4097: (17, 241)}[element_count]
    block_graph = _graph(model_width=model_width, intermediate_width=paired_width)
    specs = (
        _parameter_spec(
            _graph(input_width=paired_width, model_width=model_width),
            "input_projection.weight",
        ),
        _parameter_spec(block_graph, "blocks.00000000.up_projection.weight"),
        _parameter_spec(block_graph, "blocks.00000000.gate_projection.weight"),
        _parameter_spec(block_graph, "blocks.00000000.down_projection.weight"),
        _parameter_spec(
            _graph(model_width=model_width, output_width=paired_width),
            "output_projection.weight",
        ),
    )
    assert all(math.prod(spec.shape) == element_count for spec in specs)
    return specs


_MATRIX_BOUNDARY_CASES = tuple(
    (spec, element_count)
    for element_count in (4095, 4096, 4097)
    for spec in _matrix_specs_for(element_count)
)


class WhenTheDynamicCodebooksAreReconstructed:
    @pytest.mark.parametrize(
        ("kind", "published", "payload_sha256", "text_sha256"),
        (
            (
                "signed_first_moment",
                SIGNED_FIRST_MOMENT_CODEBOOK,
                _SIGNED_PAYLOAD_SHA256,
                _SIGNED_TEXT_SHA256,
            ),
            (
                "unsigned_second_moment",
                UNSIGNED_SECOND_MOMENT_CODEBOOK,
                _UNSIGNED_PAYLOAD_SHA256,
                _UNSIGNED_TEXT_SHA256,
            ),
        ),
        ids=("signed", "unsigned"),
    )
    def should_match_all_entries_and_both_frozen_digests(
        self,
        kind: TableIdentity,
        published: FloatTensor,
        payload_sha256: str,
        text_sha256: str,
    ) -> None:
        # Given: one published table materialized from the retained bitsandbytes payload

        # When: its entries and both canonical serializations are observed
        payload = _payload_bytes(published)
        text = _text_bytes(published)

        # Then: all 256 fp32 words and both retained payload/text identities agree
        assert published.shape == (256,)
        assert published.dtype == np.dtype(np.float32)
        assert hashlib.sha256(payload).hexdigest() == payload_sha256
        assert hashlib.sha256(text).hexdigest() == text_sha256
        assert bool(np.all(published[1:] > published[:-1]))
        assert np.count_nonzero(published == np.float32(0.0)) == (
            1 if kind == "signed_first_moment" else 0
        )
        selected_codes = [0, 127, 254, 255] if kind == "signed_first_moment" else [0, 254, 255]
        expected_bits = (
            [0xBF7E_3333, 0x0000_0000, 0x3F7E_3333, 0x3F80_0000]
            if kind == "signed_first_moment"
            else [0x336C_3924, 0x3F7F_199A, 0x3F80_0000]
        )
        assert published[selected_codes].view(np.uint32).tolist() == expected_bits


class WhenScaleOneKnownValuesAreEncoded:
    def should_match_every_signed_first_moment_code(self) -> None:
        # Given: both signed zeros and every frozen signed scale-one known value
        values = np.asarray(
            [-1.0, -0.5, -0.1, -0.01, -0.0001, -0.0, 0.0, 0.0001, 0.01, 0.1, 0.5, 1.0],
            dtype=np.float32,
        )

        # When: the signed first-moment codec encodes the single nonzero-scale block
        encoded = encode_first_moment(values)

        # Then: every code is exact and both input zero signs select sole zero code 127
        assert encoded.moment_code.tolist() == [
            0,
            35,
            64,
            96,
            120,
            127,
            127,
            134,
            158,
            190,
            219,
            255,
        ]
        assert encoded.moment_scale.view(np.uint32).tolist() == [0x3F80_0000]
        assert decode_moment(encoded).view(np.uint32).tolist() == [
            0xBF7E_3333,
            0xBF00_3333,
            0xBDC9_EB85,
            0xBC1F_3B64,
            0xB8BA_1F4B,
            0x0000_0000,
            0x0000_0000,
            0x38BA_1F4B,
            0x3C1F_3B64,
            0x3DC9_EB85,
            0x3F00_3333,
            0x3F80_0000,
        ]

    def should_match_every_unsigned_second_moment_code(self) -> None:
        # Given: every frozen unsigned scale-one known value
        values = np.asarray([0.0, 1e-8, 1e-6, 1e-4, 0.01, 0.1, 0.5, 1.0], dtype=np.float32)

        # When: the unsigned second-moment codec encodes the single block
        encoded = encode_second_moment(values)

        # Then: every code and the exact unit scale are pinned
        assert encoded.moment_code.tolist() == [0, 0, 2, 14, 62, 126, 183, 255]
        assert encoded.moment_scale.view(np.uint32).tolist() == [0x3F80_0000]
        assert decode_moment(encoded).view(np.uint32).tolist() == [
            0x336C_3924,
            0x336C_3924,
            0x3550_0998,
            0x38C5_EB31,
            0x3C21_8937,
            0x3DCB_5C29,
            0x3EFE_9999,
            0x3F80_0000,
        ]


class WhenAnExactCodebookMidpointIsEncoded:
    @pytest.mark.parametrize(
        ("kind", "midpoint_bits", "expected_lower_code"),
        (
            ("signed_first_moment", 0x3F05_9999, 220),
            ("unsigned_second_moment", 0x3DF8_0000, 129),
        ),
        ids=("signed", "unsigned"),
    )
    def should_choose_the_lower_numeric_code(
        self, kind: TableIdentity, midpoint_bits: int, expected_lower_code: int
    ) -> None:
        # Given: an exact fp32 midpoint followed by an endpoint that fixes scale to one
        midpoint = np.asarray([midpoint_bits], dtype=np.uint32).view(np.float32)[0]
        values = np.asarray([midpoint, 1.0], dtype=np.float32)

        # When: binary64 distances to the exact fp32 table entries tie
        encoded = (
            encode_first_moment(values)
            if kind == "signed_first_moment"
            else encode_second_moment(values)
        )

        # Then: the lower numeric byte code wins the tie
        assert int(encoded.moment_code[0]) == expected_lower_code

    @pytest.mark.parametrize(
        ("value_bits", "expected_codes", "expected_scale_bits"),
        (
            pytest.param(
                (0x0000_0001, 0x8000_0001, 0x006C_E3EE),
                (127, 127, 255),
                0x006C_E3EE,
                id="duplicate-zero-lower-code",
            ),
            pytest.param(
                (0x0000_0009, 0x8000_0009, 0x0000_004F),
                (191, 63, 255),
                0x0000_004F,
                id="double-rounding-producer-codes",
            ),
        ),
    )
    def should_match_the_frozen_subnormal_producer_bytes(
        self,
        value_bits: tuple[int, ...],
        expected_codes: tuple[int, ...],
        expected_scale_bits: int,
    ) -> None:
        # Given: one frozen signed-subnormal producer row and its independent expected bytes
        values = np.asarray(value_bits, dtype=np.uint32).view(np.float32)

        # When: the producer encodes the original moments before any decoded approximation
        encoded = encode_first_moment(values)

        # Then: its lower-code and double-rounding-sensitive bytes remain pinned
        assert encoded.moment_code.tolist() == list(expected_codes)
        assert encoded.moment_scale.view(np.uint32).tolist() == [expected_scale_bits]


class WhenAZeroScaleBlockIsEncoded:
    def should_publish_only_canonical_positive_zero_scales_and_codes(self) -> None:
        # Given: two signed-zero first-moment blocks and two zero second-moment blocks
        first = np.full(257, -0.0, dtype=np.float32)
        second = np.zeros(257, dtype=np.float32)

        # When: each zero tensor is encoded across a final partial block
        encoded_first = encode_first_moment(first)
        encoded_second = encode_second_moment(second)

        # Then: zero blocks canonicalize signs, codes, and every scale bit
        assert encoded_first.moment_code.tolist() == [127] * 257
        assert encoded_second.moment_code.tolist() == [0] * 257
        assert encoded_first.moment_scale.view(np.uint32).tolist() == [0, 0]
        assert encoded_second.moment_scale.view(np.uint32).tolist() == [0, 0]


class WhenTheFinalBlockIsPartial:
    @pytest.mark.parametrize(
        ("element_count", "scale_count"),
        ((1, 1), (255, 1), (257, 2)),
        ids=("one-element", "full-minus-one", "full-plus-one"),
    )
    def should_round_trip_every_legal_partial_length(
        self, element_count: int, scale_count: int
    ) -> None:
        # Given: a tensor whose final codec block has one of the required boundary lengths
        values = np.ones(element_count, dtype=np.float32)

        # When: it is encoded and decoded through row-major blocks
        encoded = encode_first_moment(values)
        decoded = decode_moment(encoded)

        # Then: shape, block count, endpoint codes, and decoded bits remain exact
        assert encoded.moment_scale.shape == (scale_count,)
        assert encoded.moment_code.tolist() == [255] * element_count
        assert np.array_equal(decoded.view(np.uint32), values.view(np.uint32))


class WhenTensorLocalRowMajorLayoutIsApplied:
    def should_capture_a_noncontiguous_logical_tensor_in_row_major_order(self) -> None:
        # Given: a transposed fp32 view whose logical row-major order differs from storage order
        noncontiguous = np.transpose(np.arange(1, 13, dtype=np.float32).reshape(3, 4))
        contiguous = np.array(noncontiguous, dtype=np.float32, order="C", copy=True)

        # When: each representation is encoded as one logical parameter tensor
        observed = encode_first_moment(noncontiguous)
        expected = encode_first_moment(contiguous)

        # Then: shape and payload follow logical row-major order, independent of source strides
        assert observed.moment_code.shape == noncontiguous.shape
        assert np.array_equal(observed.moment_code, expected.moment_code)
        assert np.array_equal(observed.moment_scale, expected.moment_scale)

    def should_restart_block_scales_at_each_tensor_boundary(self) -> None:
        # Given: two short tensors with different maxima that would share one block if joined
        first = np.full(128, 0.25, dtype=np.float32)
        first[0] = np.float32(1.0)
        second = np.full(128, 0.25, dtype=np.float32)
        second[0] = np.float32(0.5)

        # When: they are encoded separately and also as an intentionally joined control
        first_encoding = encode_first_moment(first)
        second_encoding = encode_first_moment(second)
        joined_encoding = encode_first_moment(np.concatenate((first, second)))

        # Then: each tensor owns its scale, while the joined control demonstrably differs
        assert first_encoding.moment_scale.tolist() == [1.0]
        assert second_encoding.moment_scale.tolist() == [0.5]
        assert joined_encoding.moment_scale.tolist() == [1.0]
        assert int(second_encoding.moment_code[0]) == _UNIT_ENDPOINT_CODE
        assert int(joined_encoding.moment_code[128]) == _HALF_SCALE_ONE_CODE


class WhenA4097ElementMatrixIsEncoded:
    def should_match_the_integrated_first_and_second_moment_payload_digests(self) -> None:
        # Given: signed zeros, an interior probe, fifteen zero blocks, and one-element final blocks
        first = np.zeros((17, 241), dtype=np.float32)
        first.reshape(-1)[:4] = (1.0, -0.0, 0.0, 0.5078125)
        first.reshape(-1)[-1] = -0.25
        second = np.zeros((17, 241), dtype=np.float32)
        second.reshape(-1)[:4] = (1.0, 0.12109375, 0.0, 0.5)
        second.reshape(-1)[-1] = 0.0625

        # When: both moments traverse all seventeen tensor-local blocks
        encoded_first = encode_first_moment(first)
        encoded_second = encode_second_moment(second)

        # Then: complete code and scale payloads match the independent frozen vectors
        assert hashlib.sha256(encoded_first.moment_code.tobytes()).hexdigest() == (
            "d88b4336d3cd96b1d40ecdfc4fd2c6044813cbef343a57cb02e4e8ab6a2eaedc"
        )
        assert hashlib.sha256(encoded_first.moment_scale.tobytes()).hexdigest() == (
            "ed3fe6dc89e6eddfdeb887246268344798b4b0f3364e533a71b2beb857a536bb"
        )
        assert hashlib.sha256(encoded_second.moment_code.tobytes()).hexdigest() == (
            "141ff03227fa037239f74028506cfcdeab3b31d9fe83cf9fd21285ae2713beb2"
        )
        assert hashlib.sha256(encoded_second.moment_scale.tobytes()).hexdigest() == (
            "bd9217535fb8c2509e4ae6c298df7352ed1171ff93df977016b65370cbe82263"
        )


class WhenQ8EligibilityIsDerivedFromTheGraphRole:
    @pytest.mark.parametrize(
        ("spec", "element_count"),
        _MATRIX_BOUNDARY_CASES,
        ids=(
            "input_projection_weight-4095",
            "block_up_projection_weight-4095",
            "block_gate_projection_weight-4095",
            "block_down_projection_weight-4095",
            "output_projection_weight-4095",
            "input_projection_weight-4096",
            "block_up_projection_weight-4096",
            "block_gate_projection_weight-4096",
            "block_down_projection_weight-4096",
            "output_projection_weight-4096",
            "input_projection_weight-4097",
            "block_up_projection_weight-4097",
            "block_gate_projection_weight-4097",
            "block_down_projection_weight-4097",
            "output_projection_weight-4097",
        ),
    )
    def should_apply_the_threshold_to_every_matrix_role(
        self, spec: ParameterSpec, element_count: int
    ) -> None:
        # Given: every canonical matrix role across the 4095, 4096, and 4097 boundaries

        # When: eligibility is derived from its authenticated GRAPH-001 role and shape
        observed = is_q8_eligible(spec)

        # Then: only matrix counts at or above 4096 select q8
        assert observed is (element_count >= _Q8_THRESHOLD)

    @pytest.mark.parametrize(
        "parameter_name",
        (
            "blocks.00000000.normalization_scale",
            "final_normalization.normalization_scale",
            "output_projection.bias",
        ),
        ids=("block-normalization", "final-normalization", "output-bias"),
    )
    def should_keep_a_4096_element_one_dimensional_parameter_in_fp32(
        self, parameter_name: str
    ) -> None:
        # Given: a one-dimensional normalization scale or bias with exactly 4096 elements
        graph = _graph(model_width=4096, output_width=4096)

        # When: eligibility is derived from its authenticated nonmatrix role
        observed = is_q8_eligible(_parameter_spec(graph, parameter_name))

        # Then: its size cannot override the matrix-only rule
        assert observed is False
