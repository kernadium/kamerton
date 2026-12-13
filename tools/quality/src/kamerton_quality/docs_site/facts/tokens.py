"""One token syntax for every generated number: ``{{fact:KEY}}`` or ``{{fact:KEY|FORMAT}}``.

KEY is a dotted path into the fact table that the readers build from the repository's settings
(list items by index). An unknown key, an unknown format or a value of the wrong kind stops the
build; a page never shows a blank or a guessed number.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Mapping
from decimal import ROUND_HALF_UP, Decimal
from functools import partial

_TOKEN = re.compile(r"\{\{fact:([A-Za-z0-9_.\-]+)(?:\|([a-z0-9_]+))?\}\}")
_ANY_TOKEN = re.compile(r"\{\{[^{}]*\}\}")
_MINUS = "\u2212"
_COUNT_WORDS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty",
)  # fmt: skip
_SCALES = ((10**9, "billion"), (10**6, "million"), (10**3, "thousand"))


class FactError(ValueError):
    """A page asks for a fact the readers do not provide, or in a form it cannot take."""


def _integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise FactError(f"not an integer: {value!r}")
    return int(value)


def _decimal(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise FactError(f"not a number: {value!r}")
    return Decimal(str(value)) if isinstance(value, float) else Decimal(value)


def significant(value: object, digits: int) -> str:
    """Rounded half up to ``digits`` significant digits, plain digits, true minus sign."""
    number = _decimal(value)
    if number == 0:
        return "0"
    rounded = number.quantize(Decimal(1).scaleb(number.adjusted() - digits + 1), ROUND_HALF_UP)
    text = f"{rounded:f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace("-", _MINUS)


def fixed(value: object, places: int) -> str:
    """Rounded half up to ``places`` decimal places, true minus sign."""
    rounded = _decimal(value).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)
    text = f"{rounded:f}"
    return (text if text.strip("-0.") else text.lstrip("-")).replace("-", _MINUS)


def count_word(value: object) -> str:
    number = _integer(value)
    return _COUNT_WORDS[number] if 0 <= number < len(_COUNT_WORDS) else f"{number:,}"


def about_two(value: object) -> str:
    """Two significant digits in words: about 4.3 billion."""
    number = _decimal(value)
    rounded = number.quantize(Decimal(1).scaleb(number.adjusted() - 1), ROUND_HALF_UP)
    for scale, name in _SCALES:
        if rounded >= scale:
            return f"about {(rounded / Decimal(scale)).normalize():f} {name}"
    return f"{_integer(value):,}"


def power_of_ten(value: object) -> str:
    """A power of ten as TeX: 10^{-6}."""
    number = _decimal(value)
    exponent = number.adjusted()
    if number != Decimal(1).scaleb(exponent):
        raise FactError(f"not a power of ten: {value!r}")
    return f"10^{{{exponent}}}"


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def nearest_power_of_ten(value: object) -> str:
    """A value that rounds to one power of ten at one significant digit, written 10⁻⁸."""
    number = _decimal(value)
    rounded = number.quantize(Decimal(1).scaleb(number.adjusted()), ROUND_HALF_UP)
    if rounded != Decimal(1).scaleb(rounded.adjusted()):
        raise FactError(f"not close to a power of ten: {value!r}")
    return "10" + str(rounded.adjusted()).translate(_SUPERSCRIPT)


def _significant_form(digits: int, value: object) -> str:
    return significant(value, digits)


def _fixed_form(places: int, value: object) -> str:
    return fixed(value, places)


def _plain(value: object) -> str:
    if isinstance(value, (dict, list)):
        raise FactError("a table or list is not a printable fact")
    return str(value)


FORMATS: Mapping[str, Callable[[object], str]] = {
    "raw": _plain,
    "int": lambda value: f"{_integer(value):,}",
    "num": lambda value: f"{float(_decimal(value)):g}".replace("-", _MINUS),
    "signed": lambda value: f"{float(_decimal(value)):g}".replace("-", _MINUS),
    "pct": lambda value: f"{float(_decimal(value)) * 100:g}%",
    "count_word": count_word,
    "count_word_cap": lambda value: count_word(value).capitalize(),
    "about2": about_two,
    "lower": lambda value: _plain(value).lower(),
    "tex_pow10": power_of_ten,
    "pow10": nearest_power_of_ten,
    **{f"sig{digits}": partial(_significant_form, digits) for digits in range(1, 9)},
    **{f"f{places}": partial(_fixed_form, places) for places in range(13)},
}


def _step(node: object, parts: list[str], start: int) -> tuple[object, int]:
    """One step down the table; a mapping key may itself contain dots (longest key first)."""
    if isinstance(node, list) and parts[start].isdigit() and int(parts[start]) < len(node):
        return node[int(parts[start])], start + 1
    if isinstance(node, dict):
        for end in range(len(parts), start, -1):
            key = ".".join(parts[start:end])
            if key in node:
                return node[key], end
    raise FactError("unknown fact: " + ".".join(parts))


def lookup(table: Mapping[str, object], key: str) -> object:
    parts = key.split(".")
    node: object = table
    index = 0
    while index < len(parts):
        node, index = _step(node, parts, index)
    return node


def format_fact(table: Mapping[str, object], key: str, form: str = "raw") -> str:
    if form not in FORMATS:
        raise FactError(f"unknown fact format {form!r} for {key}")
    return FORMATS[form](lookup(table, key))


def expand(text: str, table: Mapping[str, object], *, escape: bool = True, where: str = "") -> str:
    """Replace every fact token; any other ``{{...}}`` left over stops the build."""

    def replace(match: re.Match[str]) -> str:
        try:
            value = format_fact(table, match.group(1), match.group(2) or "raw")
        except FactError as error:
            raise FactError(f"{where}: {error}") from error
        return html.escape(value) if escape else value

    expanded = _TOKEN.sub(replace, text)
    leftover = _ANY_TOKEN.search(expanded)
    if leftover is not None:
        raise FactError(f"{where}: unresolved token {leftover.group(0)}")
    return expanded
