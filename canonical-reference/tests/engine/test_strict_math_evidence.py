"""The construction behind the strict-math statements: every admitted input is evaluated at 256
and 512 bits and rounded once to binary32; anything else is answered exactly or refused."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Final, cast

import pytest

from kamerton_canonical.data_type import binary32
from kamerton_canonical.diagnostics.elementary_envelope import (
    EnvelopeReviewEvidence,
    canonical_strict_math_route,
)
from kamerton_canonical.random_number_generation.errors import RandomInputError
from kamerton_canonical.random_number_generation.strict_normal_math import CanonicalNormalMath

_ROOT: Final = Path(__file__).resolve().parents[3]
_STATEMENTS: Final = _ROOT / "spec/assets/tolerance/strict-math"
_THIS_TEST: Final = "canonical-reference/tests/engine/test_strict_math_evidence.py"
_BINARY32_PRECISION: Final = 24
_ONE_BITS: Final = 0x3F80_0000
_SMALLEST_SUBNORMAL_BITS: Final = 0x0000_0001
_LARGEST_FINITE_BITS: Final = 0x7F7F_FFFF
_POSITIVE_INFINITY_BITS: Final = 0x7F80_0000


def _bits(value: float) -> int:
    return int.from_bytes(struct.pack("<f", value), "little")


@pytest.mark.parametrize(
    ("call", "operation", "operands"),
    (
        pytest.param(lambda math32: math32.log32(2.0), "log", (_bits(2.0),), id="log"),
        pytest.param(
            lambda math32: math32.div32(1.0, 3.0), "divide", (_bits(1.0), _bits(3.0)), id="divide"
        ),
        pytest.param(lambda math32: math32.sqrt32(2.0), "square_root", (_bits(2.0),), id="sqrt"),
    ),
)
def test_should_evaluate_at_both_precisions_when_an_admitted_input_is_computed(
    monkeypatch: pytest.MonkeyPatch,
    call: Callable[[CanonicalNormalMath], float],
    operation: str,
    operands: tuple[int, ...],
) -> None:
    # Given: the route's evaluation, observed at each precision it uses
    observed: list[tuple[str, tuple[int, ...], int]] = []
    evaluate = binary32._evaluate_bits

    def recording(name: binary32._Operation, values: tuple[int, ...], precision: int) -> int:
        observed.append((name, values, precision))
        return evaluate(name, values, precision)

    monkeypatch.setattr(binary32, "_evaluate_bits", recording)
    # When: an admitted input is computed
    result = call(CanonicalNormalMath())
    # Then: the operation runs at 256 and at 512 bits, and the result is the 256-bit rounding
    assert observed == [(operation, operands, 256), (operation, operands, 512)]
    assert _bits(result) == evaluate(cast(binary32._Operation, operation), operands, 256)


@pytest.mark.parametrize(
    "call",
    (
        pytest.param(lambda math32: math32.log32(2.0), id="log"),
        pytest.param(lambda math32: math32.div32(1.0, 3.0), id="divide"),
        pytest.param(lambda math32: math32.sqrt32(2.0), id="sqrt"),
    ),
)
def test_should_refuse_when_the_two_precisions_round_differently(
    monkeypatch: pytest.MonkeyPatch, call: Callable[[CanonicalNormalMath], float]
) -> None:
    # Given: an evaluation whose 512-bit result rounds to another binary32 value
    def disagreeing(_name: str, _values: tuple[int, ...], precision: int) -> int:
        return _ONE_BITS if precision == binary32._PRECISIONS[0] else _ONE_BITS + 1

    monkeypatch.setattr(binary32, "_evaluate_bits", disagreeing)
    # When: an admitted input is computed
    with pytest.raises(RuntimeError) as refusal:
        call(CanonicalNormalMath())
    # Then: the route refuses instead of choosing one of them
    assert "disagree" in str(refusal.value)


@pytest.mark.parametrize(
    "call",
    (
        pytest.param(lambda math32: math32.log32(0.0), id="log-zero"),
        pytest.param(lambda math32: math32.log32(-1.0), id="log-negative"),
        pytest.param(lambda math32: math32.log32(math.inf), id="log-infinity"),
        pytest.param(lambda math32: math32.log32(math.nan), id="log-nan"),
        pytest.param(lambda math32: math32.div32(1.0, 0.0), id="divide-by-zero"),
        pytest.param(lambda math32: math32.div32(math.inf, 1.0), id="divide-infinity"),
        pytest.param(lambda math32: math32.div32(1.0, math.nan), id="divide-nan"),
        pytest.param(lambda math32: math32.sqrt32(-1.0), id="sqrt-negative"),
        pytest.param(lambda math32: math32.sqrt32(math.inf), id="sqrt-infinity"),
        pytest.param(lambda math32: math32.div32(1.0, 1e40), id="not-binary32"),
    ),
)
def test_should_refuse_an_input_when_it_is_outside_the_admitted_domain(
    monkeypatch: pytest.MonkeyPatch, call: Callable[[CanonicalNormalMath], float]
) -> None:
    # Given: an input outside the route's admitted domain, and the evaluation observed
    evaluated: list[tuple[object, ...]] = []

    def observed(*arguments: object) -> int:
        evaluated.append(arguments)
        return _ONE_BITS

    monkeypatch.setattr(binary32, "_evaluate_bits", observed)
    # When: it is computed
    with pytest.raises(RandomInputError):
        call(CanonicalNormalMath())
    # Then: it is refused before any evaluation
    assert evaluated == []


@pytest.mark.parametrize(
    ("call", "expected"),
    (
        pytest.param(lambda math32: math32.div32(0.0, 3.0), 0.0, id="positive-zero-dividend"),
        pytest.param(lambda math32: math32.div32(-0.0, 3.0), -0.0, id="negative-zero-dividend"),
        pytest.param(lambda math32: math32.div32(0.0, -3.0), -0.0, id="zero-over-negative"),
        pytest.param(lambda math32: math32.sqrt32(0.0), 0.0, id="sqrt-positive-zero"),
        pytest.param(lambda math32: math32.sqrt32(-0.0), -0.0, id="sqrt-negative-zero"),
    ),
)
def test_should_answer_exactly_without_evaluation_when_an_operand_is_zero(
    monkeypatch: pytest.MonkeyPatch,
    call: Callable[[CanonicalNormalMath], float],
    expected: float,
) -> None:
    # Given: an evaluation that must not run
    def unused(*_arguments: object) -> int:
        raise AssertionError("a zero operand must not be evaluated")

    monkeypatch.setattr(binary32, "_evaluate_bits", unused)
    # When: a zero dividend or a zero square-root operand is computed
    result = call(CanonicalNormalMath())
    # Then: the exact signed zero is returned
    assert _bits(result) == _bits(expected)


@pytest.mark.parametrize(
    ("numerator", "denominator", "expected"),
    (
        pytest.param(2**24 + 1, 2**24, _ONE_BITS, id="midpoint-ties-to-even-down"),
        pytest.param(2**24 + 3, 2**24, _ONE_BITS + 2, id="midpoint-ties-to-even-up"),
        pytest.param(2**24 + 2, 2**24, _ONE_BITS + 1, id="exact-neighbour"),
        pytest.param(1, 2**150, 0, id="half-smallest-subnormal-to-zero"),
        pytest.param(3, 2**150, _SMALLEST_SUBNORMAL_BITS + 1, id="subnormal-midpoint-to-even"),
        pytest.param(
            2**128 - 2**103, 1, _POSITIVE_INFINITY_BITS, id="midpoint-above-max-overflows"
        ),
        pytest.param(2**128 - 2**104, 1, _LARGEST_FINITE_BITS, id="largest-finite"),
    ),
)
def test_should_round_once_to_the_nearest_even_value_when_a_result_is_converted(
    numerator: int, denominator: int, expected: int
) -> None:
    # Given: an exact value at 512 bits between binary32 neighbours, on a tie, or at the limits
    context = binary32.context(512)
    value = context.fdiv(context.mpf(numerator), context.mpf(denominator))
    # When: it is rounded to binary32
    rounded = binary32.mpf_to_binary32_bits(value)
    # Then: it is the nearest binary32 value, ties to even, with subnormals and overflow exact
    assert rounded == expected


def test_should_keep_the_precisions_that_make_one_rounding_correct_when_the_route_is_pinned() -> (
    None
):
    # Given: the route as pinned
    # When: its two working precisions are read
    low, high = binary32._PRECISIONS
    # Then: they are the published ones, and the lower one is wide enough for one correct
    # rounding of quotients and square roots to binary32 (at least 2 x 24 + 2 bits)
    assert (low, high) == (256, 512)
    assert low >= 2 * _BINARY32_PRECISION + 2


@pytest.mark.parametrize(
    ("name", "claim"),
    (
        pytest.param(
            "binary32-division-and-square-root.txt",
            "division and square root in the canonical strict-math route are correctly rounded",
            id="division-and-square-root",
        ),
        pytest.param(
            "binary32-log.txt",
            "log in the canonical strict-math route is checked at two precisions",
            id="log",
        ),
    ),
)
def test_should_name_this_test_when_a_statement_is_published(name: str, claim: str) -> None:
    # Given: one published strict-math statement
    text = " ".join((_STATEMENTS / name).read_text(encoding="utf-8").split())
    # When: its claim and its proof reference are read
    # Then: it states exactly its claim and names this test as the proof of its construction
    assert claim in text
    assert _THIS_TEST in text


@pytest.mark.parametrize(
    ("name", "evidence_id"),
    (
        pytest.param(
            "binary32-division-and-square-root.txt",
            "binary32-division-and-square-root-correctly-rounded",
            id="division-and-square-root",
        ),
        pytest.param("binary32-log.txt", "binary32-log-checked-at-two-precisions", id="log"),
    ),
)
def test_should_pin_the_statement_bytes_when_the_route_lists_its_evidence(
    name: str, evidence_id: str
) -> None:
    # Given: one published statement and the admitted strict-math route
    digest = hashlib.sha256((_STATEMENTS / name).read_bytes()).hexdigest()
    # When: the route's evidence records are read
    evidence = canonical_strict_math_route().review_evidence
    # Then: the statement's record pins exactly its bytes
    assert EnvelopeReviewEvidence(evidence_id=evidence_id, evidence_sha256=digest) in evidence


def test_should_list_only_the_published_statements_when_the_route_is_admitted() -> None:
    # Given: the published statement files
    published = sorted(path.name for path in _STATEMENTS.glob("*.txt"))
    # When: the route's evidence is read
    evidence_ids = [item.evidence_id for item in canonical_strict_math_route().review_evidence]
    # Then: every record is one of the statements, one record per statement
    assert published == ["binary32-division-and-square-root.txt", "binary32-log.txt"]
    assert evidence_ids == [
        "binary32-division-and-square-root-correctly-rounded",
        "binary32-log-checked-at-two-precisions",
    ]
