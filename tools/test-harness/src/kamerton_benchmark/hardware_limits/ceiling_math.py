"""Shared exact-time utilization, TFLOPS formatting, and threshold math for machine references."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, localcontext
from typing import Final

from ..jsonio import BenchmarkError
from ..statistics import decimal_text

NS_PER_SECOND: Final = Decimal(1_000_000_000)
_NS_PER_TFLOP_UNIT: Final = Decimal(1_000)
_DECIMAL_PLACES: Final = Decimal("1e-18")
_DECIMAL_DIGITS: Final = 12
_WIDE_PREC: Final = 80
_ONE: Final = Decimal("1")


def format_bounded_decimal(value: Decimal, *, direction: str = "nearest") -> str:
    """Format a positive Decimal as bounded non-scientific text (<= 40 ASCII characters)."""
    if value <= 0:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "reference value must be positive")
    rounding = (
        ROUND_CEILING
        if direction == "up"
        else (ROUND_FLOOR if direction == "down" else ROUND_HALF_UP)
    )
    with localcontext() as ctx:
        ctx.prec = _WIDE_PREC
        with localcontext() as sig_ctx:
            sig_ctx.prec = _DECIMAL_DIGITS
            sig_ctx.rounding = rounding
            rounded = +value
        rounded = max(rounded, _DECIMAL_PLACES)
        if rounded >= Decimal("1e20"):
            rounded = rounded.quantize(_ONE, rounding=rounding)
        return decimal_text(rounded)


def format_tflops(value: Decimal) -> str:
    """Format a positive matrix-work rate in TFLOPS cleanly with one unit spelling."""
    if value <= 0:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "TFLOPS rate must be positive")
    if value >= Decimal("9.95"):
        return f"{value.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)} TFLOPS"
    if value >= Decimal("0.995"):
        return f"{value.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)} TFLOPS"
    if value >= Decimal("0.001"):
        return f"{value.quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)} TFLOPS"
    return "<0.001 TFLOPS"


def exceeds_reference_time(reference_seconds: Decimal, observed_ns: Decimal) -> bool:
    """True when the observed duration is strictly faster than the reference time."""
    if reference_seconds <= 0 or observed_ns <= 0:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "timing values must be positive")
    with localcontext() as ctx:
        ctx.prec = _WIDE_PREC
        return observed_ns < reference_seconds * NS_PER_SECOND


def utilization_share(reference_seconds: Decimal, observed_ns: Decimal) -> str:
    """Unclipped utilization ratio (reference_time / observed_time), consistent around 1.0."""
    if reference_seconds <= 0 or observed_ns <= 0:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "timing values must be positive")
    with localcontext() as ctx:
        ctx.prec = _WIDE_PREC
        ratio = (reference_seconds * NS_PER_SECOND) / observed_ns
        if ratio == _ONE:
            return "1"
        direction = "up" if ratio > _ONE else "down"
        return format_bounded_decimal(ratio, direction=direction)


def achieved_tflops(matrix_operations: int, observed_ns: Decimal) -> str:
    """Reached matrix-work rate in TFLOPS: matrix_operations / (observed_ns * 1000)."""
    if matrix_operations <= 0 or observed_ns <= 0:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "matrix work and timing must be positive")
    with localcontext() as ctx:
        ctx.prec = _WIDE_PREC
        tflops = Decimal(matrix_operations) / (observed_ns * _NS_PER_TFLOP_UNIT)
        return format_bounded_decimal(tflops)


__all__ = [
    "NS_PER_SECOND",
    "achieved_tflops",
    "exceeds_reference_time",
    "format_bounded_decimal",
    "format_tflops",
    "utilization_share",
]
