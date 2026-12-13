"""Bounded strict-JSON tokenization for the runner request boundary."""

from std.collections import Dict, List
from std.math import isfinite

from kamerton_mojo.configuration.canonical_json import (
    _current_json_byte,
    _scan_json_number_lexeme,
    _take_json_byte,
)
from kamerton_mojo.runner.errors import RunnerRequestError
from kamerton_mojo.runner.types import (
    RunnerJsonToken,
    RunnerJsonTokenKind,
)


comptime _MAXIMUM_JSON_DEPTH = 64


def _token(kind: RunnerJsonTokenKind, text: String = "") -> RunnerJsonToken:
    return RunnerJsonToken(_kind=kind, _text=text)


struct _JsonParser(Movable):
    var _bytes: List[UInt8]
    var _offset: Int
    var _tokens: List[RunnerJsonToken]

    def __init__(out self, bytes: List[UInt8]):
        self._bytes = bytes.copy()
        self._offset = 0
        self._tokens = List[RunnerJsonToken]()

    def parse(mut self) raises RunnerRequestError -> List[RunnerJsonToken]:
        if (
            len(self._bytes) >= 3
            and self._bytes[0] == 0xEF
            and self._bytes[1] == 0xBB
            and self._bytes[2] == 0xBF
        ):
            raise RunnerRequestError.format
        try:
            _ = String(from_utf8=self._bytes)
        except _:
            raise RunnerRequestError.format
        self._skip_whitespace()
        self._value(0)
        self._skip_whitespace()
        if self._offset != len(self._bytes):
            raise RunnerRequestError.format
        return self._tokens.copy()

    def _value(mut self, depth: Int) raises RunnerRequestError:
        self._skip_whitespace()
        var current = self._current()
        if current == UInt16(ord("{")):
            self._object(depth)
        elif current == UInt16(ord("[")):
            self._array(depth)
        elif current == UInt16(ord('"')):
            self._tokens.append(
                _token(RunnerJsonTokenKind.string, self._string())
            )
        elif current == UInt16(ord("t")):
            self._keyword("true")
            self._tokens.append(_token(RunnerJsonTokenKind.boolean_true))
        elif current == UInt16(ord("f")):
            self._keyword("false")
            self._tokens.append(_token(RunnerJsonTokenKind.boolean_false))
        elif current == UInt16(ord("n")):
            self._keyword("null")
            self._tokens.append(_token(RunnerJsonTokenKind.null))
        elif current == UInt16(ord("-")) or (
            current >= UInt16(ord("0")) and current <= UInt16(ord("9"))
        ):
            self._tokens.append(
                _token(RunnerJsonTokenKind.number, self._number())
            )
        else:
            raise RunnerRequestError.format

    def _object(mut self, depth: Int) raises RunnerRequestError:
        self._enter_container(depth, UInt8(ord("{")))
        self._tokens.append(_token(RunnerJsonTokenKind.object_start))
        var names = Dict[String, Bool]()
        self._skip_whitespace()
        if self._take(UInt8(ord("}"))):
            self._tokens.append(_token(RunnerJsonTokenKind.object_end))
            return
        while True:
            self._skip_whitespace()
            var name = self._string()
            if name in names:
                raise RunnerRequestError.format
            names[name] = True
            self._tokens.append(_token(RunnerJsonTokenKind.member_name, name))
            self._skip_whitespace()
            self._require(UInt8(ord(":")))
            self._value(depth + 1)
            self._skip_whitespace()
            if self._take(UInt8(ord("}"))):
                self._tokens.append(_token(RunnerJsonTokenKind.object_end))
                return
            self._require(UInt8(ord(",")))

    def _array(mut self, depth: Int) raises RunnerRequestError:
        self._enter_container(depth, UInt8(ord("[")))
        self._tokens.append(_token(RunnerJsonTokenKind.array_start))
        self._skip_whitespace()
        if self._take(UInt8(ord("]"))):
            self._tokens.append(_token(RunnerJsonTokenKind.array_end))
            return
        while True:
            self._value(depth + 1)
            self._skip_whitespace()
            if self._take(UInt8(ord("]"))):
                self._tokens.append(_token(RunnerJsonTokenKind.array_end))
                return
            self._require(UInt8(ord(",")))

    def _enter_container(
        mut self, depth: Int, opening: UInt8
    ) raises RunnerRequestError:
        if depth >= _MAXIMUM_JSON_DEPTH:
            raise RunnerRequestError.format
        self._require(opening)

    def _string(mut self) raises RunnerRequestError -> String:
        self._require(UInt8(ord('"')))
        var decoded = List[UInt8]()
        while self._offset < len(self._bytes):
            var current = self._bytes[self._offset]
            if current == UInt8(ord('"')):
                self._offset += 1
                try:
                    return String(from_utf8=decoded)
                except _:
                    raise RunnerRequestError.format
            if current == UInt8(ord("\\")):
                self._offset += 1
                self._escape(decoded)
            elif current < 0x20:
                raise RunnerRequestError.format
            else:
                decoded.append(current)
                self._offset += 1
        raise RunnerRequestError.format

    def _escape(mut self, mut decoded: List[UInt8]) raises RunnerRequestError:
        if self._offset >= len(self._bytes):
            raise RunnerRequestError.format
        var escaped = self._bytes[self._offset]
        self._offset += 1
        if escaped == UInt8(ord("u")):
            self._unicode_escape(decoded)
        else:
            decoded.append(self._simple_escape_byte(escaped))

    def _simple_escape_byte(
        self, escaped: UInt8
    ) raises RunnerRequestError -> UInt8:
        if escaped == UInt8(ord('"')):
            return UInt8(ord('"'))
        if escaped == UInt8(ord("\\")):
            return UInt8(ord("\\"))
        if escaped == UInt8(ord("/")):
            return UInt8(ord("/"))
        if escaped == UInt8(ord("b")):
            return 0x08
        if escaped == UInt8(ord("f")):
            return 0x0C
        if escaped == UInt8(ord("n")):
            return 0x0A
        if escaped == UInt8(ord("r")):
            return 0x0D
        if escaped == UInt8(ord("t")):
            return 0x09
        raise RunnerRequestError.format

    def _unicode_escape(
        mut self, mut decoded: List[UInt8]
    ) raises RunnerRequestError:
        var leading = self._hex_code_unit()
        var scalar = leading
        if leading >= 0xD800 and leading <= 0xDBFF:
            self._require(UInt8(ord("\\")))
            self._require(UInt8(ord("u")))
            var trailing = self._hex_code_unit()
            if trailing < 0xDC00 or trailing > 0xDFFF:
                raise RunnerRequestError.format
            scalar = (
                UInt32(0x10000)
                + ((leading - UInt32(0xD800)) << UInt32(10))
                + trailing
                - UInt32(0xDC00)
            )
        elif leading >= 0xDC00 and leading <= 0xDFFF:
            raise RunnerRequestError.format
        self._append_utf8(decoded, scalar)

    def _hex_code_unit(mut self) raises RunnerRequestError -> UInt32:
        if self._offset > len(self._bytes) - 4:
            raise RunnerRequestError.format
        var value = UInt32(0)
        for _ in range(4):
            var byte = self._bytes[self._offset]
            var digit: UInt32
            if byte >= UInt8(ord("0")) and byte <= UInt8(ord("9")):
                digit = UInt32(byte - UInt8(ord("0")))
            elif byte >= UInt8(ord("a")) and byte <= UInt8(ord("f")):
                digit = UInt32(byte - UInt8(ord("a")) + UInt8(10))
            elif byte >= UInt8(ord("A")) and byte <= UInt8(ord("F")):
                digit = UInt32(byte - UInt8(ord("A")) + UInt8(10))
            else:
                raise RunnerRequestError.format
            value = (value << UInt32(4)) | digit
            self._offset += 1
        return value

    def _append_utf8(
        self, mut decoded: List[UInt8], scalar: UInt32
    ) raises RunnerRequestError:
        if scalar <= 0x7F:
            decoded.append(UInt8(scalar))
        elif scalar <= 0x7FF:
            decoded.append(UInt8(0xC0 | (scalar >> UInt32(6))))
            decoded.append(UInt8(0x80 | (scalar & UInt32(0x3F))))
        elif scalar <= 0xFFFF:
            decoded.append(UInt8(0xE0 | (scalar >> UInt32(12))))
            decoded.append(UInt8(0x80 | ((scalar >> UInt32(6)) & UInt32(0x3F))))
            decoded.append(UInt8(0x80 | (scalar & UInt32(0x3F))))
        elif scalar <= 0x10FFFF:
            decoded.append(UInt8(0xF0 | (scalar >> UInt32(18))))
            decoded.append(
                UInt8(0x80 | ((scalar >> UInt32(12)) & UInt32(0x3F)))
            )
            decoded.append(UInt8(0x80 | ((scalar >> UInt32(6)) & UInt32(0x3F))))
            decoded.append(UInt8(0x80 | (scalar & UInt32(0x3F))))
        else:
            raise RunnerRequestError.format

    def _number(mut self) raises RunnerRequestError -> String:
        var lexeme: String
        try:
            lexeme = _scan_json_number_lexeme(self._bytes, self._offset)
        except _:
            raise RunnerRequestError.format
        var value: Float64
        try:
            value = Float64(lexeme)
        except _:
            raise RunnerRequestError.format
        if not isfinite(value):
            raise RunnerRequestError.format
        return lexeme^

    def _keyword(mut self, spelling: String) raises RunnerRequestError:
        for byte in spelling.as_bytes():
            self._require(byte)

    def _require(mut self, expected: UInt8) raises RunnerRequestError:
        if not self._take(expected):
            raise RunnerRequestError.format

    def _take(mut self, expected: UInt8) -> Bool:
        return _take_json_byte(self._bytes, self._offset, expected)

    def _current(self) -> UInt16:
        return _current_json_byte(self._bytes, self._offset)

    def _skip_whitespace(mut self):
        while self._offset < len(self._bytes):
            var byte = self._bytes[self._offset]
            if byte != 0x20 and byte != 0x0A and byte != 0x0D and byte != 0x09:
                return
            self._offset += 1
