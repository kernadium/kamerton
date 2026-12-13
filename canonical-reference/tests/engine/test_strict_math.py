"""Focused retained-corpus checks for pinned canonical-reference binary32 math."""

import hashlib
import json
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Final, TypedDict, cast
from unittest.mock import Mock, call

import numpy as np
import pytest

import kamerton_canonical.data_type.binary32 as strict_math_module
from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.engine import ParameterSpec, parameter_specs
from kamerton_canonical.engine.initialization_scale import effective_scale
from kamerton_canonical.random_number_generation import (
    CanonicalNormalMath,
    NormalMath,
    RandomInputError,
)

_EVIDENCE_ROOT: Final = Path(__file__).resolve().parents[1] / "fixtures/strict_math"
_STRICT_MATH_SHA256: Final = "69ca5d87b2778f46621e1f26c6e243f9b37a4ee9feedd5d1b5a67ad6bd77cd51"
_SCALE_BITS_SHA256: Final = "571eb97ebde355e41ee6982b72da16f4abc767b87149c1610e8797494dce3f22"
_SCALE_INPUTS_SHA256: Final = "18afe1780ec82155dda767b00affccd0671fdf7f20d6687f399314069676bd51"
_BINARY32_EXPONENT_MASK: Final = 0xFF
_NEGATIVE_ONE_AND_HALF_BITS: Final = 0xBFC0_0000
_POSITIVE_INFINITY_BITS: Final = 0x7F80_0000
_NEGATIVE_TWO_TO_FORTY_SIX_BITS: Final = 0xD680_0000
_EXPECTED_SCALE_ROWS: Final = 30


class _Expected(TypedDict, total=False):
    bits: str
    flags: int


class _UnaryRow(TypedDict):
    input_bits: str
    expected: _Expected


class _DivisionRow(TypedDict):
    numerator_bits: str
    denominator_bits: str
    expected: _Expected


class _OperationRows(TypedDict):
    log32: list[_UnaryRow]
    sqrt32: list[_UnaryRow]
    div32: list[_DivisionRow]


class _StrictMathCorpus(TypedDict):
    operations: _OperationRows


type _ScaleConfiguration = Mapping[str, str | int]


class _ScaleInputs(TypedDict):
    configurations: list[_ScaleConfiguration]


class _ScaleRow(TypedDict):
    config: str
    family: str
    depth_policy: str
    role_class: str
    effective_bits: str


class _ScaleCorpus(TypedDict):
    rows: list[_ScaleRow]


def _authenticated_json(name: str, expected_sha256: str) -> object:
    payload = (_EVIDENCE_ROOT / name).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == expected_sha256
    return cast(object, json.loads(payload))


def _float_from_hex(raw_bits: str) -> float:
    return cast(float, struct.unpack("<f", struct.pack("<I", int(raw_bits, 16)))[0])


def _float_bits_hex(value: float) -> str:
    return f"{cast(int, struct.unpack('<I', struct.pack('<f', value))[0]):08x}"


def _is_finite_bits(raw_bits: int) -> bool:
    return (raw_bits >> 23) & _BINARY32_EXPONENT_MASK != _BINARY32_EXPONENT_MASK


def _assert_finite_expected(value: float, expected: _Expected) -> None:
    assert _float_bits_hex(value) == expected["bits"]


class WhenNormalMathConsumesTheAuthenticatedKatCorpus:
    def should_match_every_supported_log_row(self) -> None:
        # Given: the authenticated strict-math corpus and its pinned implementation
        corpus = cast(
            _StrictMathCorpus,
            _authenticated_json("strict-math-kats.json", _STRICT_MATH_SHA256),
        )
        normal_math = CanonicalNormalMath()

        # When: every supported and refused logarithm row is replayed
        # Then: every supported result matches exactly and every unsupported row refuses
        for row in corpus["operations"]["log32"]:
            raw_bits = int(row["input_bits"], 16)
            value = _float_from_hex(row["input_bits"])
            supported = _is_finite_bits(raw_bits) and raw_bits >> 31 == 0 and raw_bits != 0
            if supported:
                _assert_finite_expected(normal_math.log32(value), row["expected"])
            else:
                with pytest.raises(RandomInputError):
                    normal_math.log32(value)

    def should_match_every_supported_square_root_row(self) -> None:
        # Given: the authenticated strict-math corpus and its pinned implementation
        corpus = cast(
            _StrictMathCorpus,
            _authenticated_json("strict-math-kats.json", _STRICT_MATH_SHA256),
        )
        normal_math = CanonicalNormalMath()

        # When: every supported and refused square-root row is replayed
        # Then: every supported result matches exactly and every unsupported row refuses
        for row in corpus["operations"]["sqrt32"]:
            raw_bits = int(row["input_bits"], 16)
            value = _float_from_hex(row["input_bits"])
            supported = _is_finite_bits(raw_bits) and (
                raw_bits >> 31 == 0 or raw_bits & 0x7FFF_FFFF == 0
            )
            if supported:
                _assert_finite_expected(normal_math.sqrt32(value), row["expected"])
            else:
                with pytest.raises(RandomInputError):
                    normal_math.sqrt32(value)

    def should_match_every_supported_division_row_including_overflow(self) -> None:
        # Given: the authenticated strict-math corpus and its pinned implementation
        corpus = cast(
            _StrictMathCorpus,
            _authenticated_json("strict-math-kats.json", _STRICT_MATH_SHA256),
        )
        normal_math = CanonicalNormalMath()

        # When: every supported, overflowing, and refused division row is replayed
        # Then: finite bits, overflow sign, and domain refusals all match the corpus
        for row in corpus["operations"]["div32"]:
            numerator_bits = int(row["numerator_bits"], 16)
            denominator_bits = int(row["denominator_bits"], 16)
            numerator = _float_from_hex(row["numerator_bits"])
            denominator = _float_from_hex(row["denominator_bits"])
            supported = (
                _is_finite_bits(numerator_bits)
                and _is_finite_bits(denominator_bits)
                and denominator_bits & 0x7FFF_FFFF != 0
            )
            if not supported:
                with pytest.raises(RandomInputError):
                    normal_math.div32(numerator, denominator)
            elif "bits" in row["expected"]:
                _assert_finite_expected(normal_math.div32(numerator, denominator), row["expected"])
            else:
                observed = normal_math.div32(numerator, denominator)
                assert math.isinf(observed) and observed > 0.0


class WhenTheStrictNormalInterfaceIsUsed:
    def should_satisfy_the_normal_math_protocol_and_identify_both_precisions(self) -> None:
        # Given: the strict normal implementation viewed through its public protocol
        normal_math: NormalMath = CanonicalNormalMath()

        # When: its identity and independent witness precisions are inspected
        # Then: both are the exact pinned contract values
        assert normal_math.identity == "mpmath_1_3_0_dual_256_512_binary32_rne_v1"
        assert strict_math_module._PRECISIONS == (256, 512)

    def should_refuse_inputs_outside_the_finite_binary32_domain(self) -> None:
        # Given: the strict normal implementation
        normal_math = CanonicalNormalMath()

        # When: values outside each operation's finite binary32 domain are submitted
        # Then: every invalid input refuses instead of being silently coerced
        with pytest.raises(RandomInputError, match="positive"):
            normal_math.log32(0.0)
        with pytest.raises(RandomInputError, match="nonnegative"):
            normal_math.sqrt32(-1.0)
        with pytest.raises(RandomInputError, match="nonzero"):
            normal_math.div32(1.0, -0.0)
        with pytest.raises(RandomInputError, match="finite binary32"):
            normal_math.log32(0.1)
        with pytest.raises(RandomInputError, match="finite binary32"):
            normal_math.sqrt32(float("inf"))

    def should_refuse_a_foreign_scalar_even_when_its_value_is_binary32(self) -> None:
        # Given: an exactly representable NumPy scalar outside the built-in float contract
        normal_math = CanonicalNormalMath()

        # When: the foreign scalar reaches the strict public boundary
        # Then: it is refused rather than silently coerced
        with pytest.raises(RandomInputError, match="finite binary32"):
            normal_math.log32(cast(float, np.float32(1.0)))

    def should_translate_host_float_overflow_into_a_domain_refusal(self) -> None:
        # Given: a finite host float one step beyond the binary32 finite range
        normal_math = CanonicalNormalMath()
        overflowing_value = float.fromhex("0x1p+128")

        # When: the value is checked at the strict public boundary
        with pytest.raises(RandomInputError, match="finite binary32") as refusal:
            normal_math.sqrt32(overflowing_value)

        # Then: the host conversion failure is retained as the refusal cause
        assert isinstance(refusal.value.__cause__, OverflowError)

    def should_refuse_when_operation_precision_witnesses_disagree(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the two pinned precision legs round one logarithm differently
        precision_witness = Mock(side_effect=(0x3F80_0000, 0x3F80_0001))
        monkeypatch.setattr(strict_math_module, "_evaluate_bits", precision_witness)

        # When: the logarithm is requested through the public strict interface
        with pytest.raises(RuntimeError, match="precision witnesses disagree"):
            CanonicalNormalMath().log32(1.0)

        # Then: both pinned legs were consulted for the same operation and operand
        assert precision_witness.call_args_list == [
            call("log", (0x3F80_0000,), 256),
            call("log", (0x3F80_0000,), 512),
        ]

    def should_refuse_a_different_mpmath_version(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a runtime whose reported mpmath version differs from the pin
        monkeypatch.setattr(strict_math_module, "_PINNED_MPMATH_VERSION", "1.3.1")

        # When: the strict implementation is constructed
        # Then: it refuses before producing any canonical value
        with pytest.raises(RuntimeError, match=r"requires mpmath 1\.3\.1"):
            CanonicalNormalMath()


class WhenExactBinary32HelpersReachSignedBoundaries:
    def should_normalize_a_negative_denominator_before_rounding(self) -> None:
        # Given: the exact rational value three divided by negative two

        # When: the signed denominator is normalized and rounded to binary32
        raw_bits = strict_math_module._round_ratio_to_binary32_bits(3, -2)

        # Then: the result is exact negative one-and-a-half
        assert raw_bits == _NEGATIVE_ONE_AND_HALF_BITS

    def should_overflow_when_significand_rounding_carries_the_maximum_exponent(self) -> None:
        # Given: the exact halfway value between maximum finite binary32 and infinity
        halfway_numerator = (1 << 128) - (1 << 103)

        # When: round-to-nearest-even carries the significand into exponent 128
        raw_bits = strict_math_module._round_ratio_to_binary32_bits(halfway_numerator, 1)

        # Then: the positive-infinity encoding is returned
        assert raw_bits == _POSITIVE_INFINITY_BITS

    def should_preserve_a_negative_sign_for_an_integer_ratio_product(self) -> None:
        # Given: opposite-signed exact powers whose component exponents sum nonnegative

        # When: negative 2^23 is multiplied by positive 2^23
        raw_bits = strict_math_module.multiply_binary32_bits(0xCB00_0000, 0x4B00_0000)

        # Then: the exact binary32 result is negative 2^46
        assert raw_bits == _NEGATIVE_TWO_TO_FORTY_SIX_BITS


def _configuration(row: _ScaleConfiguration) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=cast(int, row["I"]),
        model_width=cast(int, row["D"]),
        intermediate_width=cast(int, row["F"]),
        block_count=cast(int, row["L"]),
        output_width=cast(int, row["O"]),
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _spec_for_role(configuration: ModelConfiguration, role_class: str) -> ParameterSpec:
    match role_class:
        case "input_projection":
            role = "input_projection_weight"
        case "block_up":
            role = "block_up_projection_weight"
        case "block_gate":
            role = "block_gate_projection_weight"
        case "block_down":
            role = "block_down_projection_weight"
        case "output_projection":
            role = "output_projection_weight"
        case _:
            raise AssertionError(f"unknown retained role class: {role_class}")
    return next(spec for spec in parameter_specs(configuration) if spec.role == role)


class WhenEffectiveScalesConsumeTheAuthenticatedScaleCorpus:
    def should_match_every_h_fanin_d1_role_and_configuration(self) -> None:
        # Given: authenticated configuration inputs and retained H/D1 scale bits
        inputs = cast(
            _ScaleInputs,
            _authenticated_json("scale-bit-inputs.json", _SCALE_INPUTS_SHA256),
        )
        corpus = cast(
            _ScaleCorpus,
            _authenticated_json("scale-bits.json", _SCALE_BITS_SHA256),
        )
        configurations = {
            cast(str, row["id"]): _configuration(row) for row in inputs["configurations"]
        }
        checked = 0

        # When: every H-family D1 role is recomputed through the strict scale path
        for row in corpus["rows"]:
            if row["family"] != "H" or row["depth_policy"] != "D1":
                continue
            configuration = configurations[row["config"]]
            spec = _spec_for_role(configuration, row["role_class"])
            assert (
                _float_bits_hex(float(effective_scale(configuration, spec)))
                == row["effective_bits"]
            )
            checked += 1

        # Then: all expected rows were visited and matched bit-exactly
        assert checked == _EXPECTED_SCALE_ROWS

    def should_refuse_a_nonrandom_parameter_role(self) -> None:
        # Given: a valid graph and a parameter role that has no random initializer
        configuration = _configuration({"id": "tiny", "I": 3, "D": 4, "F": 7, "L": 1, "O": 3})
        spec = next(spec for spec in parameter_specs(configuration) if spec.kind != "matrix_weight")

        # When: an effective random scale is requested for that role
        # Then: the strict path refuses rather than inventing a scale
        with pytest.raises(ValueError, match="has no random-matrix scale"):
            effective_scale(configuration, spec)

    def should_refuse_when_scale_precision_witnesses_disagree(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the two pinned precision legs round one inverse square root differently
        precision_witness = Mock(side_effect=(0x3F80_0000, 0x3F7F_FFFF))
        monkeypatch.setattr(strict_math_module, "_inverse_square_root_bits", precision_witness)
        configuration = _configuration({"id": "tiny", "I": 3, "D": 4, "F": 7, "L": 1, "O": 3})
        spec = _spec_for_role(configuration, "input_projection")

        # When: the public effective scale is requested
        with pytest.raises(RuntimeError, match="precision witnesses disagree"):
            effective_scale(configuration, spec)

        # Then: both pinned legs were consulted for the same fan-in
        assert precision_witness.call_args_list == [call(3, 256), call(3, 512)]
