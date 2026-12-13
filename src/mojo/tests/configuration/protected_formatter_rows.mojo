"""Protected formatter rows shared by the shim and configuration codec KATs.

The 25 exact formatter rows of the ARCH-001 inline asset
kamerton:inline-rust-config-codec-kat:1.0, unchanged and in asset order.
"""

from std.collections import List
from std.memory import bitcast


def _assert_formatted_number[
    ErrorType: Movable & Deinitable,
    format_number: def(Float64) thin raises ErrorType -> String,
    error_identifier: def(ErrorType) thin -> String,
](row_id: String, binary64_bits: UInt64, expected: String) raises:
    var observed: String
    try:
        observed = format_number(bitcast[DType.float64](binary64_bits))
    except error:
        raise Error(row_id + ":unexpected_refusal:" + error_identifier(error))
    if observed != expected:
        raise Error(row_id + ":wrong_ascii:" + observed)
    print("formatter_exact:" + row_id)


def _assert_nonfinite_number_refusal[
    ErrorType: Equatable & Movable & Deinitable,
    format_number: def(Float64) thin raises ErrorType -> String,
    error_identifier: def(ErrorType) thin -> String,
](row_id: String, binary64_bits: UInt64, expected_error: ErrorType) raises:
    var refused = False
    try:
        _ = format_number(bitcast[DType.float64](binary64_bits))
    except error:
        refused = True
        if error != expected_error:
            raise Error(row_id + ":wrong_refusal:" + error_identifier(error))
    if not refused:
        raise Error(row_id + ":nonfinite_value_was_formatted")
    print("nonfinite_refusal:" + row_id)


@fieldwise_init
struct _FormatterRow(ImplicitlyCopyable):
    var row_id: String
    var binary64_bits: UInt64
    var expected: String


def _protected_formatter_rows() -> List[_FormatterRow]:
    """All 25 rows in asset order: first, boundary, then rounding rows."""
    var rows = _first_protected_formatter_rows()
    for row in _boundary_protected_formatter_rows():
        rows.append(row)
    for row in _rounding_protected_formatter_rows():
        rows.append(row)
    return rows^


def _first_protected_formatter_rows() -> List[_FormatterRow]:
    return [
        _FormatterRow("rfc8785_zero", 0x0000000000000000, "0"),
        _FormatterRow("rfc8785_minus_zero", 0x8000000000000000, "0"),
        _FormatterRow("rfc8785_minimum_positive", 0x0000000000000001, "5e-324"),
        _FormatterRow(
            "rfc8785_minimum_negative", 0x8000000000000001, "-5e-324"
        ),
        _FormatterRow(
            "rfc8785_maximum_positive",
            0x7FEFFFFFFFFFFFFF,
            "1.7976931348623157e+308",
        ),
        _FormatterRow(
            "rfc8785_maximum_negative",
            0xFFEFFFFFFFFFFFFF,
            "-1.7976931348623157e+308",
        ),
        _FormatterRow(
            "rfc8785_maximum_positive_integer",
            0x4340000000000000,
            "9007199254740992",
        ),
        _FormatterRow(
            "rfc8785_maximum_negative_integer",
            0xC340000000000000,
            "-9007199254740992",
        ),
        _FormatterRow(
            "rfc8785_extended_integer",
            0x4430000000000000,
            "295147905179352830000",
        ),
    ]


def _boundary_protected_formatter_rows() -> List[_FormatterRow]:
    return [
        _FormatterRow(
            "rfc8785_below_1e23", 0x44B52D02C7E14AF5, "9.999999999999997e+22"
        ),
        _FormatterRow("rfc8785_exact_1e23", 0x44B52D02C7E14AF6, "1e+23"),
        _FormatterRow(
            "rfc8785_above_1e23", 0x44B52D02C7E14AF7, "1.0000000000000001e+23"
        ),
        _FormatterRow(
            "rfc8785_below_upper_decimal_one",
            0x444B1AE4D6E2EF4E,
            "999999999999999700000",
        ),
        _FormatterRow(
            "rfc8785_below_upper_decimal_two",
            0x444B1AE4D6E2EF4F,
            "999999999999999900000",
        ),
        _FormatterRow(
            "rfc8785_upper_exponent_boundary", 0x444B1AE4D6E2EF50, "1e+21"
        ),
        _FormatterRow(
            "rfc8785_below_lower_decimal",
            0x3EB0C6F7A0B5ED8C,
            "9.999999999999997e-7",
        ),
        _FormatterRow(
            "rfc8785_lower_decimal_boundary", 0x3EB0C6F7A0B5ED8D, "0.000001"
        ),
    ]


def _rounding_protected_formatter_rows() -> List[_FormatterRow]:
    return [
        _FormatterRow(
            "rfc8785_fraction_rounding_two",
            0x41B3DE4355555553,
            "333333333.3333332",
        ),
        _FormatterRow(
            "rfc8785_fraction_rounding_quarter",
            0x41B3DE4355555554,
            "333333333.33333325",
        ),
        _FormatterRow(
            "rfc8785_fraction_rounding_three",
            0x41B3DE4355555555,
            "333333333.3333333",
        ),
        _FormatterRow(
            "rfc8785_fraction_rounding_four",
            0x41B3DE4355555556,
            "333333333.3333334",
        ),
        _FormatterRow(
            "rfc8785_fraction_rounding_tail",
            0x41B3DE4355555557,
            "333333333.33333343",
        ),
        _FormatterRow(
            "rfc8785_negative_fraction",
            0xBECBF647612F3696,
            "-0.0000033333333333333333",
        ),
        _FormatterRow(
            "rfc8785_round_to_even", 0x43143FF3C1CB0959, "1424953923781206.2"
        ),
        _FormatterRow(
            "ecmascript_midpoint_discriminator",
            0x42D75AFE235124E8,
            "102718312891539.62",
        ),
    ]
