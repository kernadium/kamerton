"""Readable numbers: harness decimals rounded and rescaled for display, never recomputed."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

# contract: SI time units; the harness reports durations in nanoseconds.
NANOSECONDS_PER_UNIT = (
    (Decimal(1_000_000_000), "s"),
    (Decimal(1_000_000), "ms"),
    (Decimal(1_000), "µs"),
    (Decimal(1), "ns"),
)


def significant(decimal_text: str, digits: int = 3) -> str:
    """Round a harness decimal string for reading; the exact value stays in the detail view."""

    try:
        value = Decimal(decimal_text)
    except InvalidOperation:
        return decimal_text
    if value == 0:
        return "0"
    rounded = round(value, digits - 1 - value.adjusted())
    return f"{rounded.normalize():f}"


def display_scale(nanoseconds: Decimal) -> tuple[Decimal, str]:
    """The largest unit in which the value is at least one, e.g. 2.65e9 ns reads as seconds."""

    for scale, unit in NANOSECONDS_PER_UNIT:
        if abs(nanoseconds) >= scale:
            return scale, unit
    return NANOSECONDS_PER_UNIT[-1]


def format_nanoseconds(decimal_text: str) -> str:
    try:
        nanoseconds = Decimal(decimal_text)
    except InvalidOperation:
        return f"{decimal_text} ns"
    scale, unit = display_scale(nanoseconds)
    return f"{significant(str(nanoseconds / scale))} {unit}"
