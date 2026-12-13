"""The two exact number-format tables, written from the decoded format facts."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from typing import cast

_ORDER = ("fp32", "bf16", "tf32", "fp16", "e4m3fn", "e4m3fnuz", "e5m2", "e5m2fnuz", "int8", "int4")
_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_SHORT_DIGITS = 18


def _pow2(exponent: int) -> str:
    return "2" + str(exponent).translate(_SUPERSCRIPT)


def _approx(text: str) -> str:
    """Shown in full when short, else five significant digits times a power of ten."""
    if len(text) <= _SHORT_DIGITS:
        return f"{int(text):,}" if "." not in text else text
    number = Decimal(text)
    exponent = number.adjusted()
    mantissa = number.scaleb(-exponent).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return f"≈ {mantissa} \u00d7 10{str(exponent).translate(_SUPERSCRIPT)}"


def _derivation_row(fmt: dict[str, object]) -> str:
    patterns = f"{_pow2(cast(int, fmt['bits']))} = {cast(int, fmt['patterns']):,}"
    distinct = f"{cast(int, fmt['distinct_finite']):,}"
    if fmt["kind"] == "int":
        symmetric = cast(int, fmt["distinct_symmetric"])
        return (
            f"<tr><td>{fmt['name']}</td><td>{patterns}</td><td>none</td><td>none</td><td>1</td>"
            f"<td>{distinct} ({symmetric:,} symmetric)</td></tr>"
        )
    return (
        f"<tr><td>{fmt['name']}</td><td>{patterns}</td><td>{cast(int, fmt['nan_patterns']):,}</td>"
        f"<td>{cast(int, fmt['inf_patterns']):,}</td><td>{fmt['zero_patterns']}</td>"
        f"<td>{distinct}</td></tr>"
    )


def _exact_row(fmt: dict[str, object]) -> str:
    if fmt["kind"] == "int":
        return (
            f"<tr><td>{fmt['name']}</td><td>two's complement, {fmt['bits']} bits</td>"
            f"<td>{int(cast(str, fmt['largest'])):,}</td>"
            "<td>1</td><td>none</td><td>1</td><td>1</td></tr>"
        )
    significand, exponent = cast(str, fmt["largest_exact"]).split(" \u00d7 2^")
    below_two = 2 - Fraction(significand)  # largest = (2 - 2^-j) x 2^k exactly
    bits = below_two.denominator.bit_length() - 1
    if below_two != Fraction(1, 1 << bits):
        raise ValueError(f"{fmt['key']}: the largest value is not (2 - 2^-j) x 2^k")
    cells = (
        f"1 · {fmt['exponent_bits']} · {fmt['fraction_bits']}, bias {fmt['bias']}",
        f"(2 \u2212 {_pow2(-bits)}) \u00d7 {_pow2(int(exponent))}"
        f"<br>{_approx(_text(fmt, 'largest'))}",
        _power_cell(fmt, "smallest_normal_pow2", "smallest_normal"),
        _power_cell(fmt, "smallest_subnormal_pow2", "smallest_subnormal"),
        _power_cell(fmt, "next_after_one_pow2", "step_at_one"),
        f"{cast(int, fmt['values_1_to_2']):,}",
    )
    return f"<tr><td>{fmt['name']}</td>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"


def _text(fmt: dict[str, object], key: str) -> str:
    return cast(str, fmt[key])


def _power_cell(fmt: dict[str, object], power: str, value: str) -> str:
    return f"{_pow2(cast(int, fmt[power]))}<br>{_approx(_text(fmt, value))}"


_HEADS = {
    "nf-derivation": (
        "Type", "Bit patterns", "NaN", "Infinity", "Zero patterns", "Distinct finite values",
    ),
    "nf-exact": (
        "Type", "Sign · exponent · fraction, bias", "Largest", "Smallest normal",
        "Smallest subnormal", "Step at 1", "Values in [1, 2)",
    ),
}  # fmt: skip


def number_table(name: str, formats: dict[str, dict[str, object]]) -> str:
    if name not in _HEADS:
        raise ValueError("unknown facts table: " + name)
    row = _derivation_row if name == "nf-derivation" else _exact_row
    head = "".join(f'<th scope="col">{title}</th>' for title in _HEADS[name])
    body = "".join(row(formats[key]) for key in _ORDER)
    return f'<table class="nf-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
