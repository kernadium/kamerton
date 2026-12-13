"""Consuming-binary source KAT for the formatter seam."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration.ryu_js_formatter_ffi import (
    RyuJsFormatterError,
    _format_canonical_number,
    _RYU_JS_FORMATTER_ABI_SYMBOL,
    _RYU_JS_PACKAGE_CHECKSUM_SHA256,
    _RYU_JS_PACKAGE_DEFAULT_FEATURES,
    _RYU_JS_PACKAGE_ENABLED_FEATURES,
    _RYU_JS_PACKAGE_LICENSE,
    _RYU_JS_PACKAGE_NAME,
    _RYU_JS_PACKAGE_VERSION,
)
from tests.configuration.protected_formatter_rows import (
    _assert_formatted_number,
    _assert_nonfinite_number_refusal,
    _protected_formatter_rows,
)


def _formatter_error_id(error: RyuJsFormatterError) -> String:
    return error.identifier()


def _assert_format(
    row_id: String, binary64_bits: UInt64, expected: String
) raises:
    _assert_formatted_number[
        RyuJsFormatterError, _format_canonical_number, _formatter_error_id
    ](row_id, binary64_bits, expected)


def _assert_nonfinite_refusal(row_id: String, binary64_bits: UInt64) raises:
    _assert_nonfinite_number_refusal[
        RyuJsFormatterError, _format_canonical_number, _formatter_error_id
    ](row_id, binary64_bits, RyuJsFormatterError.nonfinite)


def test_should_bind_selected_dependency_when_source_kat_is_built() raises:
    # Given: The exact Packet18-A dependency, licence, and one-symbol ABI identity.
    # When: The consuming Mojo binary observes its compiled seam constants.
    # Then: The source candidate remains pinned without activating config routing.
    assert_equal(_RYU_JS_PACKAGE_NAME, "ryu-js")
    assert_equal(_RYU_JS_PACKAGE_VERSION, "1.0.4")
    assert_equal(_RYU_JS_PACKAGE_DEFAULT_FEATURES, False)
    assert_equal(_RYU_JS_PACKAGE_ENABLED_FEATURES, "none")
    assert_equal(
        _RYU_JS_PACKAGE_CHECKSUM_SHA256,
        "1f232fd0249f55adbe7f15bee58bbbd3d40708000b84e6482066d2ba599e08a9",
    )
    assert_equal(_RYU_JS_PACKAGE_LICENSE, "Apache-2.0 OR BSL-1.0")
    assert_equal(
        _RYU_JS_FORMATTER_ABI_SYMBOL,
        "kamerton_ryu_js_format_binary64",
    )


def test_should_match_protected_formatter_rows_when_shim_is_consumed() raises:
    # Given: The 25 exact formatter rows of the unchanged protected inline asset.
    var rows = _protected_formatter_rows()
    # When: The AOT Mojo consumer calls the selected one-function Rust shim.
    for row in rows:
        _assert_format(row.row_id, row.binary64_bits, row.expected)
    # Then: Every observed row ID and exact ASCII spelling is retained in output.
    assert_equal(len(rows), 25)


def test_should_refuse_protected_nonfinite_rows_when_shim_is_consumed() raises:
    # Given: The two nonfinite rows from the unchanged protected inline asset.
    # When: The AOT Mojo consumer calls the selected one-function Rust shim.
    _assert_nonfinite_refusal("rfc8785_nan_refusal", 0x7FFFFFFFFFFFFFFF)
    _assert_nonfinite_refusal(
        "rfc8785_positive_infinity_refusal", 0x7FF0000000000000
    )
    # Then: Both are typed refusals before any JSON publication path exists.


def test_should_match_independent_writer_regressions_when_values_straddle_power_of_two_boundaries() raises:
    # Given: Six retained Node bit-to-JSON discriminators around two exact powers of two.
    # When: The existing selected Ryu-js helper is consumed by the native Mojo writer path.
    _assert_format(
        "writer_below_2pow_minus25", 0x3E5FFFFFFFFFFFFF, "2.980232238769531e-8"
    )
    _assert_format(
        "writer_exact_2pow_minus25", 0x3E60000000000000, "2.9802322387695312e-8"
    )
    _assert_format(
        "writer_above_2pow_minus25", 0x3E60000000000001, "2.980232238769532e-8"
    )
    _assert_format(
        "writer_below_2pow_minus958",
        0x040FFFFFFFFFFFFF,
        "4.104536801298376e-289",
    )
    _assert_format(
        "writer_exact_2pow_minus958",
        0x0410000000000000,
        "4.1045368012983762e-289",
    )
    _assert_format(
        "writer_above_2pow_minus958",
        0x0410000000000001,
        "4.104536801298377e-289",
    )
    # Then: Every expected ASCII spelling matches the independent retained writer evidence exactly.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
