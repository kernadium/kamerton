"""Bit identity of the shared mpmath witness contexts with a fresh context for every evaluation."""

import random
from collections.abc import Callable
from typing import Final, Literal, cast

import pytest

import kamerton_canonical.data_type.binary32 as binary32_module
from kamerton_canonical.data_type.binary32 import MpfValue, MpmathContext

type _Operation = Literal["log", "divide", "square_root"]
type _FreshEvaluation = Callable[[MpmathContext, tuple[MpfValue, ...]], MpfValue]

# Exact results within 6e-5 ulp of a binary32 midpoint, from a 600-bit search of 68,192 operands.
_LOG_HARD: Final = (
    0x3F7F_FFFE,  # 1 - 2^-23: its logarithm lies 4e-8 ulp from a midpoint
    0x3F80_0006,
    0x3F7F_FFF4,
    0x1A2C_DCA9,
    0x7455_504B,
    0x3F80_0014,
    0x3F7F_FFD8,
    0x5C2E_5A37,
    0x51C4_2FA5,
    0x25A2_BC2C,
    0x3F80_001C,
    0x3F7F_FFC8,
)
# 4^k (1 - 2^-24), next to the perfect squares 4^(k+1): each root lies 2^-27 ulp below a midpoint.
_SQUARE_ROOT_HARD: Final = tuple(0x407F_FFFF + (step << 24) for step in range(12))
_PERFECT_SQUARES: Final = (0x3E80_0000, 0x3F80_0000, 0x4080_0000, 0x4180_0000)
# Integer widths whose inverse square root lies within 2.4e-5 ulp of a midpoint (1 to 200,000).
_HARD_WIDTHS: Final = (85598, 137605, 135451, 109646, 98191, 21237, 84948, 56383)
_MODEL_WIDTHS: Final = (1, 2, 3, 4, 16, 32, 48, 64, 170, 256, 682)
_DIVISION_HARD: Final = (
    (0x1D3F_AF50, 0x13D7_5FB5),
    (0x069B_8200, 0x4A59_6B9A),
    (0x60ED_C4A9, 0x01AE_FD4F),
    (0x162D_0211, 0x3878_D9DD),
    (0x7963_2D6A, 0x69AE_682B),
    (0x4947_BC5E, 0x3933_0A33),
    (0x5774_EA60, 0x34ED_FF1E),
    (0x4FA3_B3CC, 0x2A4D_9F59),
)
# Exact halves: each quotient lies exactly on a subnormal midpoint and rounds to even.
_DIVISION_TIES: Final = (
    (0x0000_0003, 0x4000_0000),
    (0x0000_0005, 0x4000_0000),
    (0x0000_0007, 0x4000_0000),
    (0x0080_0001, 0x4000_0000),
    (0x8000_0003, 0x4000_0000),
)
_SUBNORMAL_AND_LARGEST: Final = (0x0000_0001, 0x0000_0002, 0x0040_0000, 0x007F_FFFF, 0x7F7F_FFFF)
_DIVISION_EDGES: Final = (
    (0x7F7F_FFFF, 0x3F80_0000),
    (0x7F7F_FFFF, 0x4000_0000),
    (0x7F7F_FFFF, 0x3F00_0000),
    (0x3F80_0000, 0x7F7F_FFFF),
    (0x0000_0001, 0x3F80_0000),
    (0x0000_0001, 0x0000_0003),
    (0x007F_FFFF, 0x0000_0001),
    (0xC000_0000, 0x4040_0000),
)
_LARGEST_FINITE_BITS: Final = 0x7F7F_FFFF
_SIGN_SHIFT: Final = 31
_SAMPLE_SIZE: Final = 200
_WIDTH_SAMPLE_SIZE: Final = 50
_WIDTH_SAMPLE_LIMIT: Final = 1 << 20
_FRESH_EVALUATIONS: Final[dict[_Operation, _FreshEvaluation]] = {
    "log": lambda fresh, values: fresh.log(values[0]),
    "divide": lambda fresh, values: fresh.fdiv(values[0], values[1]),
    "square_root": lambda fresh, values: fresh.sqrt(values[0]),
}


def _finite_positive_bits(sample: random.Random) -> int:
    return sample.randrange(1, _LARGEST_FINITE_BITS + 1)


def _operation_cases() -> list[tuple[_Operation, tuple[int, ...]]]:
    sample = random.Random(20261113)
    logs = [*_LOG_HARD, *_SUBNORMAL_AND_LARGEST]
    logs += [_finite_positive_bits(sample) for _ in range(_SAMPLE_SIZE)]
    roots = [*_SQUARE_ROOT_HARD, *_PERFECT_SQUARES, *_SUBNORMAL_AND_LARGEST]
    roots += [_finite_positive_bits(sample) for _ in range(_SAMPLE_SIZE)]
    divisions = [*_DIVISION_HARD, *_DIVISION_TIES, *_DIVISION_EDGES]
    for _ in range(_SAMPLE_SIZE):
        sign = sample.getrandbits(1) << _SIGN_SHIFT
        divisions.append((_finite_positive_bits(sample) | sign, _finite_positive_bits(sample)))
    cases: list[tuple[_Operation, tuple[int, ...]]] = [("log", (raw,)) for raw in logs]
    cases += [("square_root", (raw,)) for raw in roots]
    cases += [("divide", pair) for pair in divisions]
    return cases


def _width_cases() -> list[int]:
    sample = random.Random(20261114)
    widths = [*_HARD_WIDTHS, *_MODEL_WIDTHS]
    return widths + [sample.randrange(1, _WIDTH_SAMPLE_LIMIT) for _ in range(_WIDTH_SAMPLE_SIZE)]


def _agreed(low: int, high: int) -> int:
    if low != high:
        raise RuntimeError("mpmath precision witnesses disagree at binary32 rounding")
    return low


def _fresh_operation_bits(operation: _Operation, operands: tuple[int, ...]) -> int:
    """The evaluation as it ran before sharing: a new context for every precision and call."""
    witnesses = []
    for precision in binary32_module._PRECISIONS:
        fresh = binary32_module.context(precision)
        values = tuple(binary32_module._mpf_from_binary32(fresh, raw) for raw in operands)
        evaluated = _FRESH_EVALUATIONS[operation](fresh, values)
        witnesses.append(binary32_module.mpf_to_binary32_bits(evaluated))
    return _agreed(*witnesses)


def _fresh_inverse_square_root_bits(width: int) -> int:
    witnesses = []
    for precision in binary32_module._PRECISIONS:
        fresh = binary32_module.context(precision)
        reciprocal = fresh.fdiv(fresh.mpf(1), fresh.sqrt(fresh.mpf(width)))
        witnesses.append(binary32_module.mpf_to_binary32_bits(reciprocal))
    return _agreed(*witnesses)


def _outcome(function: Callable[..., int], *arguments: object) -> str:
    try:
        return f"0x{function(*arguments):08X}"
    except RuntimeError as error:
        return f"refused: {error}"


def _mismatches() -> list[str]:
    differing = []
    for operation, operands in _operation_cases():
        shared = _outcome(binary32_module.stable_operation_bits, operation, operands)
        fresh = _outcome(_fresh_operation_bits, operation, operands)
        if shared != fresh:
            text = ", ".join(f"0x{raw:08X}" for raw in operands)
            differing.append(f"{operation}({text}): shared {shared}, fresh {fresh}")
    for width in _width_cases():
        shared = _outcome(binary32_module.stable_inverse_square_root_bits, width)
        fresh = _outcome(_fresh_inverse_square_root_bits, width)
        if shared != fresh:
            differing.append(f"inverse_square_root({width}): shared {shared}, fresh {fresh}")
    return differing


class WhenSharedWitnessContextsEvaluateStrictMath:
    def should_match_fresh_contexts_bit_for_bit_on_hard_and_random_operands(self) -> None:
        # Given: near-midpoint results, exact ties, subnormal and largest operands, a seeded sample
        # When: each operation runs through the shared contexts and through fresh contexts
        differing = _mismatches()

        # Then: every result and every refusal is the same
        assert differing == []

    def should_detect_shared_contexts_with_the_wrong_precision(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: shared contexts that quietly round at 32 bits instead of 256 and 512
        wrong = {precision: binary32_module.context(32) for precision in (256, 512)}
        monkeypatch.setattr(binary32_module, "_witness_context", wrong.__getitem__)

        # When: the same comparison runs
        differing = _mismatches()

        # Then: a hard square root next to a perfect square exposes the wrong precision
        assert any(line.startswith("square_root(0x407FFFFF)") for line in differing)

    def should_refuse_after_a_shared_context_changes_precision(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the 256-bit witness context has been changed to 255 bits after creation
        monkeypatch.setattr(binary32_module._witness_context(256), "prec", 255)

        # When: an operation needs that context
        # Then: the evaluation refuses instead of rounding at the wrong precision
        with pytest.raises(RuntimeError, match="changed its precision or rounding"):
            binary32_module.stable_operation_bits("square_root", (0x4080_0000,))

    def should_refuse_after_a_shared_context_changes_rounding(self) -> None:
        # Given: the 512-bit witness context now rounds toward minus infinity, changed in place
        state = cast(list[object], vars(binary32_module._witness_context(512))["_prec_rounding"])
        state[1] = "f"
        try:
            # When: an operation needs that context
            # Then: the evaluation refuses instead of rounding the wrong way
            with pytest.raises(RuntimeError, match="changed its precision or rounding"):
                binary32_module.stable_inverse_square_root_bits(3)
        finally:
            state[1] = "n"

    def should_keep_one_context_per_precision_and_a_fresh_public_context(self) -> None:
        # Given: the module's witness contexts and its public context factory
        # When: each is asked twice for the same precision
        first_witness = binary32_module._witness_context(256)
        second_witness = binary32_module._witness_context(256)

        # Then: the witness context is one object and the public context is new each time
        assert first_witness is second_witness
        assert binary32_module.context(256) is not binary32_module.context(256)
