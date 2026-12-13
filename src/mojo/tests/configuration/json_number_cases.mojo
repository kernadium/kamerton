"""Independent binary64 reference vectors for decimal-to-float parsing.

Bits: CPython float, verified by exact rational nearest-even distances.
Canonical text: independent Python rfc8785, not the Mojo formatter under test.
Configuration outcomes retain canonical spelling and the 53-bit integer policy.
Every edge-case decimal token and native probe token is retained verbatim.
"""

from std.collections import List
from std.testing import assert_equal


struct _NumberCase(ImplicitlyCopyable):
    var row_id: String
    var token: String
    var bits: UInt64
    var canonical: String
    var configuration_error: String

    def __init__(
        out self,
        row_id: String,
        token: String,
        bits: UInt64,
        canonical: String,
        configuration_error: String = "",
    ):
        self.row_id = row_id
        self.token = token
        self.bits = bits
        self.canonical = canonical
        self.configuration_error = configuration_error


struct _NumberFailures(Movable):
    """Keep every row failure visible before one final assertion per consumer."""

    var _messages: List[String]

    def __init__(out self, row_count: Int):
        self._messages = List[String]()
        self.record("row_count", row_count == 36, "36", String(row_count))

    def record(
        mut self,
        row_id: String,
        holds: Bool,
        expected: String,
        observed: String,
    ):
        if not holds:
            var failure = (
                row_id + ": expected=" + expected + "; observed=" + observed
            )
            print(failure)
            self._messages.append(failure)

    def finish(self) raises:
        var message = String()
        for failure in self._messages:
            message += failure + "\n"
        assert_equal(len(self._messages), 0, message)


def _ordinary_failures() -> List[_NumberCase]:
    return [
        _NumberCase(
            "ordinary_small_1",
            "3.47329741497258e-10",
            0x3DF7DE4A182966DF,
            "3.47329741497258e-10",
        ),
        _NumberCase(
            "ordinary_small_2",
            "6.172043016233061e-12",
            0x3D9B251A47BAC135,
            "6.172043016233061e-12",
        ),
        _NumberCase(
            "ordinary_small_3",
            "-5.723814632325162e-12",
            0xBD992C713E97679E,
            "-5.723814632325162e-12",
        ),
        _NumberCase(
            "ordinary_small_4",
            "2.196358531807433e-12",
            0x3D8351C27DD7C714,
            "2.196358531807433e-12",
        ),
    ]


def _wide_mantissa_failures() -> List[_NumberCase]:
    return [
        _NumberCase(
            "tiny_mantissa",
            "3.255341322246337e-226",
            0x111ED8D6850F0832,
            "3.255341322246337e-226",
        ),
        _NumberCase(
            "negative_mantissa",
            "-4.735879789299334e-43",
            0xB7251F6B3697B9F8,
            "-4.735879789299334e-43",
        ),
        _NumberCase(
            "large_negative_mantissa",
            "-1.997396263980563e+152",
            0xDF8E8274A5B216FA,
            "-1.997396263980563e+152",
        ),
        _NumberCase(
            "large_mantissa",
            "2.0876915392093155e+17",
            0x43872D9383DC20B7,
            "208769153920931550",
            "syntax",
        ),
        _NumberCase(
            "integer_mantissa",
            "3766787295577464300",
            0x43CA23288B44ACAF,
            "3766787295577464300",
            "semantic",
        ),
    ]


def _original_probe_failures() -> List[_NumberCase]:
    return [
        _NumberCase(
            "original_integer_ulp",
            "78898799127868140",
            0x437184E0A2F38B2F,
            "78898799127868140",
            "semantic",
        ),
        _NumberCase(
            "original_loss_integer",
            "24260416354461995000",
            0x43F50AE50231EC8D,
            "24260416354461995000",
            "semantic",
        ),
        _NumberCase(
            "original_large_loss_integer",
            "267289429654785160000",
            0x442CFAC5A038CC76,
            "267289429654785160000",
            "semantic",
        ),
        _NumberCase(
            "original_loss_fraction",
            "24260416354461995000.0",
            0x43F50AE50231EC8D,
            "24260416354461995000",
            "syntax",
        ),
        _NumberCase(
            "original_large_loss_fraction",
            "267289429654785160000.0",
            0x442CFAC5A038CC76,
            "267289429654785160000",
            "syntax",
        ),
        _NumberCase(
            "original_loss_exponent",
            "2.4260416354461995e19",
            0x43F50AE50231EC8D,
            "24260416354461995000",
            "syntax",
        ),
    ]


def _integer_boundaries() -> List[_NumberCase]:
    return [
        _NumberCase(
            "safe_integer",
            "9007199254740991",
            0x433FFFFFFFFFFFFF,
            "9007199254740991",
        ),
        _NumberCase(
            "above_exact_integer",
            "9007199254740993",
            0x4340000000000000,
            "9007199254740992",
            "semantic",
        ),
        _NumberCase(
            "integer_tie_up",
            "9007199254740995",
            0x4340000000000002,
            "9007199254740996",
            "semantic",
        ),
        _NumberCase(
            "uint64_below",
            "18446744073709551615",
            0x43F0000000000000,
            "18446744073709552000",
            "semantic",
        ),
        _NumberCase(
            "uint64_limit",
            "18446744073709551616",
            0x43F0000000000000,
            "18446744073709552000",
            "semantic",
        ),
        _NumberCase(
            "uint64_above",
            "18446744073709551617",
            0x43F0000000000000,
            "18446744073709552000",
            "semantic",
        ),
        _NumberCase(
            "decimal_upper",
            "999999999999999900000",
            0x444B1AE4D6E2EF4F,
            "999999999999999900000",
            "semantic",
        ),
        _NumberCase("exponent_upper", "1e+21", 0x444B1AE4D6E2EF50, "1e+21"),
    ]


def _zero_and_subnormal_boundaries() -> List[_NumberCase]:
    return [
        _NumberCase("zero", "0", 0x0000000000000000, "0"),
        _NumberCase("negative_zero", "-0", 0x8000000000000000, "0", "syntax"),
        _NumberCase(
            "negative_fraction_zero", "-0.0", 0x8000000000000000, "0", "syntax"
        ),
        _NumberCase(
            "negative_exponent_zero",
            "-0e+100",
            0x8000000000000000,
            "0",
            "syntax",
        ),
        _NumberCase("min_subnormal", "5e-324", 0x0000000000000001, "5e-324"),
        _NumberCase(
            "negative_subnormal", "-5e-324", 0x8000000000000001, "-5e-324"
        ),
        _NumberCase(
            "largest_subnormal",
            "2.225073858507201e-308",
            0x000FFFFFFFFFFFFF,
            "2.225073858507201e-308",
        ),
        _NumberCase(
            "min_normal",
            "2.2250738585072014e-308",
            0x0010000000000000,
            "2.2250738585072014e-308",
        ),
    ]


def _finite_rounding_boundaries() -> List[_NumberCase]:
    return [
        _NumberCase(
            "underflow_below_half",
            "2.4703282292062327e-324",
            0x0000000000000000,
            "0",
            "syntax",
        ),
        _NumberCase(
            "underflow_above_half",
            "2.4703282292062328e-324",
            0x0000000000000001,
            "5e-324",
            "syntax",
        ),
        _NumberCase(
            "negative_underflow",
            "-2.4703282292062327e-324",
            0x8000000000000000,
            "0",
            "syntax",
        ),
        _NumberCase(
            "max_finite",
            "1.7976931348623157e+308",
            0x7FEFFFFFFFFFFFFF,
            "1.7976931348623157e+308",
        ),
        _NumberCase(
            "max_finite_neighbor",
            "1.7976931348623158e308",
            0x7FEFFFFFFFFFFFFF,
            "1.7976931348623157e+308",
            "syntax",
        ),
    ]


def _number_cases() -> List[_NumberCase]:
    var result = List[_NumberCase]()
    for group in [
        _ordinary_failures(),
        _wide_mantissa_failures(),
        _original_probe_failures(),
        _integer_boundaries(),
        _zero_and_subnormal_boundaries(),
        _finite_rounding_boundaries(),
    ]:
        for row in group:
            result.append(row)
    return result^
