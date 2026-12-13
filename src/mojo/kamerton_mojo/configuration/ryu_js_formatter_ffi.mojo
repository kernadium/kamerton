"""Mojo boundary to the `ryu-js` formatter shim."""

from std.collections import List
from std.ffi import external_call
from std.memory import bitcast


# Contract: this exact package/version/feature closure and
# one-function role. Configuration serialization writes every JSON number
# through this boundary, and canonical JSON admission compares each received
# number with its output.
comptime _RYU_JS_PACKAGE_NAME = "ryu-js"
comptime _RYU_JS_PACKAGE_VERSION = "1.0.4"
comptime _RYU_JS_PACKAGE_DEFAULT_FEATURES = False
comptime _RYU_JS_PACKAGE_ENABLED_FEATURES = "none"
comptime _RYU_JS_PACKAGE_CHECKSUM_SHA256 = (
    "1f232fd0249f55adbe7f15bee58bbbd3d40708000b84e6482066d2ba599e08a9"
)
comptime _RYU_JS_PACKAGE_LICENSE = "Apache-2.0 OR BSL-1.0"
comptime _RYU_JS_FORMATTER_ABI_SYMBOL = "kamerton_ryu_js_format_binary64"

# Dependency: 132 is the pinned ryu-js 1.0.4 Buffer capacity. A protected
# package-version change must reauthenticate this caller allocation.
comptime _FORMATTER_OUTPUT_CAPACITY = 132
comptime _FORMAT_STATUS_SUCCESS = UInt32(0)
comptime _FORMAT_STATUS_NONFINITE = UInt32(1)
comptime _FORMAT_STATUS_INVALID_OUTPUT = UInt32(2)
comptime _FORMAT_STATUS_INSUFFICIENT_CAPACITY = UInt32(3)


@fieldwise_init
struct RyuJsFormatterError(Equatable, ImplicitlyCopyable):
    """One private typed outcome from the formatter boundary."""

    var _variant: UInt8

    comptime nonfinite = RyuJsFormatterError(_variant=1)
    comptime abi_failure = RyuJsFormatterError(_variant=2)

    def identifier(self) -> String:
        """Return the stable source-KAT outcome spelling."""
        if self == Self.nonfinite:
            return "nonfinite"
        if self == Self.abi_failure:
            return "abi_failure"
        return "unknown_ryu_js_formatter_error"


def _format_canonical_number(
    value: Float64,
) raises RyuJsFormatterError -> String:
    """Return the pinned ECMAScript spelling without owning JSON emission."""
    var output = List[UInt8](length=_FORMATTER_OUTPUT_CAPACITY, fill=0)
    var written = List[UInt32](capacity=1)
    written.append(0)
    var status = external_call["kamerton_ryu_js_format_binary64", UInt32](
        bitcast[DType.uint64](value),
        output.unsafe_ptr(),
        UInt32(_FORMATTER_OUTPUT_CAPACITY),
        written.unsafe_ptr(),
    )
    if status == _FORMAT_STATUS_NONFINITE:
        raise RyuJsFormatterError.nonfinite
    if (
        status != _FORMAT_STATUS_SUCCESS
        or written[0] == 0
        or written[0] > UInt32(_FORMATTER_OUTPUT_CAPACITY)
    ):
        raise RyuJsFormatterError.abi_failure

    var ascii = List[UInt8](capacity=Int(written[0]))
    for index in range(Int(written[0])):
        var byte = output[index]
        if byte > 0x7F:
            raise RyuJsFormatterError.abi_failure
        ascii.append(byte)
    try:
        return String(from_utf8=ascii)
    except _:
        raise RyuJsFormatterError.abi_failure
