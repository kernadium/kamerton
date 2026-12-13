"""Strict RFC 8785 syntax for the Mojo configuration codec."""

from std.collections import List
from std.math import isfinite

from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.serialization import (
    _format_configuration_number,
)


comptime _MAXIMUM_JSON_DEPTH = 128
comptime _MAXIMUM_SAFE_JSON_INTEGER = Int64(9007199254740991)


def _syntax() -> ConfigurationError:
    return ConfigurationError.syntax


def _semantic() -> ConfigurationError:
    return ConfigurationError.semantic


def _utf16_units(value: String) -> List[UInt16]:
    """Encode an already validated UTF-8 string as comparison code units."""
    var bytes = value.as_bytes()
    var result = List[UInt16]()
    var offset = 0
    while offset < len(bytes):
        var first = bytes[offset]
        var scalar = UInt32(first)
        var width = 1
        if first >= 0xF0:
            scalar = (
                (UInt32(first & 0x07) << UInt32(18))
                | (UInt32(bytes[offset + 1] & 0x3F) << UInt32(12))
                | (UInt32(bytes[offset + 2] & 0x3F) << UInt32(6))
                | UInt32(bytes[offset + 3] & 0x3F)
            )
            width = 4
        elif first >= 0xE0:
            scalar = (
                (UInt32(first & 0x0F) << UInt32(12))
                | (UInt32(bytes[offset + 1] & 0x3F) << UInt32(6))
                | UInt32(bytes[offset + 2] & 0x3F)
            )
            width = 3
        elif first >= 0xC0:
            scalar = (UInt32(first & 0x1F) << UInt32(6)) | UInt32(
                bytes[offset + 1] & 0x3F
            )
            width = 2
        if scalar <= 0xFFFF:
            result.append(UInt16(scalar))
        else:
            var adjusted = scalar - UInt32(0x10000)
            result.append(UInt16(0xD800) + UInt16(adjusted >> UInt32(10)))
            result.append(UInt16(0xDC00) + UInt16(adjusted & UInt32(0x3FF)))
        offset += width
    return result^


def _ordered_after(left: List[UInt16], right: List[UInt16]) -> Bool:
    """Return whether right is strictly after left in UTF-16 code-unit order."""
    var shared = min(len(left), len(right))
    for index in range(shared):
        if left[index] < right[index]:
            return True
        if left[index] > right[index]:
            return False
    return len(left) < len(right)


def _insertion_sort[
    ElementType: Movable & Deinitable,
    before: def(ElementType, ElementType) thin -> Bool,
](mut items: List[ElementType]):
    for index in range(1, len(items)):
        var destination = index
        while destination > 0 and before(
            items[destination], items[destination - 1]
        ):
            items.swap_elements(destination, destination - 1)
            destination -= 1


def _safe_integer_value(lexeme: String) raises ConfigurationError -> Int64:
    """Parse the interoperable JSON integer domain without float mediation."""
    var bytes = lexeme.as_bytes()
    var negative = bytes[0] == UInt8(ord("-"))
    var start = 1 if negative else 0
    var magnitude = Int64(0)
    for index in range(start, len(bytes)):
        var digit = Int64(bytes[index] - UInt8(ord("0")))
        if magnitude > (_MAXIMUM_SAFE_JSON_INTEGER - digit) // 10:
            raise _semantic()
        magnitude = magnitude * 10 + digit
    return -magnitude if negative else magnitude


def _current_json_byte(bytes: List[UInt8], offset: Int) -> UInt16:
    if offset >= len(bytes):
        return UInt16(256)
    return UInt16(bytes[offset])


def _take_json_byte(
    bytes: List[UInt8], mut offset: Int, expected: UInt8
) -> Bool:
    if offset < len(bytes) and bytes[offset] == expected:
        offset += 1
        return True
    return False


def _scan_required_json_digits(
    bytes: List[UInt8], mut offset: Int
) raises ConfigurationError:
    var start = offset
    while offset < len(bytes):
        var byte = bytes[offset]
        if byte < UInt8(ord("0")) or byte > UInt8(ord("9")):
            break
        offset += 1
    if offset == start:
        raise _syntax()


def _scan_json_integer_digits(
    bytes: List[UInt8], mut offset: Int
) raises ConfigurationError:
    var current = _current_json_byte(bytes, offset)
    if current == UInt16(ord("0")):
        offset += 1
        current = _current_json_byte(bytes, offset)
        if current >= UInt16(ord("0")) and current <= UInt16(ord("9")):
            raise _syntax()
        return
    if current < UInt16(ord("1")) or current > UInt16(ord("9")):
        raise _syntax()
    _scan_required_json_digits(bytes, offset)


def _scan_json_number_lexeme(
    bytes: List[UInt8], mut offset: Int
) raises ConfigurationError -> String:
    var start = offset
    _ = _take_json_byte(bytes, offset, UInt8(ord("-")))
    _scan_json_integer_digits(bytes, offset)
    if _take_json_byte(bytes, offset, UInt8(ord("."))):
        _scan_required_json_digits(bytes, offset)
    var current = _current_json_byte(bytes, offset)
    if current == UInt16(ord("e")) or current == UInt16(ord("E")):
        offset += 1
        _ = _take_json_byte(bytes, offset, UInt8(ord("+"))) or _take_json_byte(
            bytes, offset, UInt8(ord("-"))
        )
        _scan_required_json_digits(bytes, offset)
    try:
        return String(from_utf8=bytes[start:offset])
    except _:
        raise _syntax()


struct _CanonicalJsonCursor(Movable):
    """One bounded cursor over caller-independent immutable bytes."""

    var _bytes: List[UInt8]
    var _offset: Int

    def __init__(out self, bytes: List[UInt8]):
        self._bytes = bytes.copy()
        self._offset = 0

    def finished(self) -> Bool:
        return self._offset == len(self._bytes)

    def starts_with(self, expected: String) -> Bool:
        var bytes = expected.as_bytes()
        if len(bytes) > len(self._bytes) - self._offset:
            return False
        for index in range(len(bytes)):
            if self._bytes[self._offset + index] != bytes[index]:
                return False
        return True

    def expect(mut self, expected: String) raises ConfigurationError:
        if not self.starts_with(expected):
            raise _syntax()
        self._offset += len(expected.as_bytes())

    def string_value(mut self) raises ConfigurationError -> String:
        self.expect('"')
        var decoded = List[UInt8]()
        while self._offset < len(self._bytes):
            var current = self._bytes[self._offset]
            if current == UInt8(ord('"')):
                self._offset += 1
                try:
                    return String(from_utf8=decoded)
                except _:
                    raise _syntax()
            if current == UInt8(ord("\\")):
                self._offset += 1
                self._escape(decoded)
            elif current < 0x20:
                raise _syntax()
            else:
                decoded.append(current)
                self._offset += 1
        raise _syntax()

    def boolean_value(mut self) raises ConfigurationError -> Bool:
        if self.starts_with("true"):
            self.expect("true")
            return True
        if self.starts_with("false"):
            self.expect("false")
            return False
        raise _syntax()

    def integer_value(mut self) raises ConfigurationError -> Int64:
        var lexeme = self.number_lexeme()
        var bytes = lexeme.as_bytes()
        for byte in bytes:
            if (
                byte == UInt8(ord("."))
                or byte == UInt8(ord("e"))
                or byte == UInt8(ord("E"))
            ):
                raise _syntax()
        var value = _safe_integer_value(lexeme)
        if String(value) != lexeme:
            raise _syntax()
        return value

    def finite_number(mut self) raises ConfigurationError -> Float64:
        var lexeme = self.number_lexeme()
        var has_fraction_or_exponent = False
        for byte in lexeme.as_bytes():
            if (
                byte == UInt8(ord("."))
                or byte == UInt8(ord("e"))
                or byte == UInt8(ord("E"))
            ):
                has_fraction_or_exponent = True
        if not has_fraction_or_exponent:
            _ = _safe_integer_value(lexeme)
        var value: Float64
        try:
            value = Float64(lexeme)
        except _:
            raise _semantic()
        if not isfinite(value):
            raise _semantic()
        if _format_configuration_number(value) != lexeme:
            raise _syntax()
        return value

    def number_lexeme(mut self) raises ConfigurationError -> String:
        return _scan_json_number_lexeme(self._bytes, self._offset)

    def root_contract_id(
        mut self,
    ) raises ConfigurationError -> Optional[String]:
        self.expect("{")
        if self._take(UInt8(ord("}"))):
            return Optional[String]()
        var previous = List[UInt16]()
        var has_previous = False
        var contract_id = Optional[String]()
        while True:
            var name = self._ordered_name(previous, has_previous)
            has_previous = True
            self.expect(":")
            if name == "contract_id" and self.starts_with('"'):
                contract_id = Optional[String](self.string_value())
            else:
                self._value(1)
            if self._take(UInt8(ord("}"))):
                return contract_id^
            self.expect(",")

    def _value(mut self, depth: Int) raises ConfigurationError:
        if depth > _MAXIMUM_JSON_DEPTH:
            raise _syntax()
        var current = self._current()
        if current == UInt16(ord("{")):
            self._object(depth)
        elif current == UInt16(ord("[")):
            self._array(depth)
        elif current == UInt16(ord('"')):
            _ = self.string_value()
        elif current == UInt16(ord("t")):
            self.expect("true")
        elif current == UInt16(ord("f")):
            self.expect("false")
        elif current == UInt16(ord("n")):
            self.expect("null")
        elif current == UInt16(ord("-")) or (
            current >= UInt16(ord("0")) and current <= UInt16(ord("9"))
        ):
            _ = self.finite_number()
        else:
            raise _syntax()

    def _object(mut self, depth: Int) raises ConfigurationError:
        self.expect("{")
        if self._take(UInt8(ord("}"))):
            return
        var previous = List[UInt16]()
        var has_previous = False
        while True:
            _ = self._ordered_name(previous, has_previous)
            has_previous = True
            self.expect(":")
            self._value(depth + 1)
            if self._take(UInt8(ord("}"))):
                return
            self.expect(",")

    def _array(mut self, depth: Int) raises ConfigurationError:
        self.expect("[")
        if self._take(UInt8(ord("]"))):
            return
        while True:
            self._value(depth + 1)
            if self._take(UInt8(ord("]"))):
                return
            self.expect(",")

    def _ordered_name(
        mut self, mut previous: List[UInt16], has_previous: Bool
    ) raises ConfigurationError -> String:
        var name = self.string_value()
        var current = _utf16_units(name)
        if has_previous and not _ordered_after(previous, current):
            raise _syntax()
        previous.clear()
        for unit in current:
            previous.append(unit)
        return name^

    def _escape(mut self, mut decoded: List[UInt8]) raises ConfigurationError:
        if self._offset >= len(self._bytes):
            raise _syntax()
        var escaped = self._bytes[self._offset]
        self._offset += 1
        if escaped == UInt8(ord('"')) or escaped == UInt8(ord("\\")):
            decoded.append(escaped)
        elif escaped == UInt8(ord("b")):
            decoded.append(0x08)
        elif escaped == UInt8(ord("f")):
            decoded.append(0x0C)
        elif escaped == UInt8(ord("n")):
            decoded.append(0x0A)
        elif escaped == UInt8(ord("r")):
            decoded.append(0x0D)
        elif escaped == UInt8(ord("t")):
            decoded.append(0x09)
        elif escaped == UInt8(ord("u")):
            self._control_escape(decoded)
        else:
            raise _syntax()

    def _control_escape(
        mut self, mut decoded: List[UInt8]
    ) raises ConfigurationError:
        if self._offset > len(self._bytes) - 4:
            raise _syntax()
        if self._bytes[self._offset] != UInt8(ord("0")) or self._bytes[
            self._offset + 1
        ] != UInt8(ord("0")):
            raise _syntax()
        var high = self._lower_hex(self._bytes[self._offset + 2])
        var low = self._lower_hex(self._bytes[self._offset + 3])
        var code = UInt8(high * 16 + low)
        if (
            code > 0x1F
            or code == 0x08
            or code == 0x09
            or code == 0x0A
            or code == 0x0C
            or code == 0x0D
        ):
            raise _syntax()
        self._offset += 4
        decoded.append(code)

    def _lower_hex(self, byte: UInt8) raises ConfigurationError -> UInt8:
        if byte >= UInt8(ord("0")) and byte <= UInt8(ord("9")):
            return byte - UInt8(ord("0"))
        if byte >= UInt8(ord("a")) and byte <= UInt8(ord("f")):
            return byte - UInt8(ord("a")) + UInt8(10)
        raise _syntax()

    def _take(mut self, expected: UInt8) -> Bool:
        return _take_json_byte(self._bytes, self._offset, expected)

    def _current(self) -> UInt16:
        return _current_json_byte(self._bytes, self._offset)


def _validate_document_contract(
    bytes: List[UInt8], expected_contract_id: String
) raises ConfigurationError:
    """Validate canonical JSON and dispatch its complete root contract identity."""
    if (
        len(bytes) >= 3
        and bytes[0] == 0xEF
        and bytes[1] == 0xBB
        and bytes[2] == 0xBF
    ):
        raise _syntax()
    try:
        _ = String(from_utf8=bytes)
    except _:
        raise _syntax()
    var cursor = _CanonicalJsonCursor(bytes)
    var contract_id = cursor.root_contract_id()
    if not cursor.finished():
        raise _syntax()
    if not contract_id or contract_id.value() != expected_contract_id:
        raise _semantic()
