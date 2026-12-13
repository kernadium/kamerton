"""The one canonical q8 hard case fixture, read in place, for the host and GPU tests."""

from std.collections import Dict, List
from std.pathlib import Path
from kamerton_mojo.optimizer import OptimizerMomentKind
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.types import RunnerJsonToken, RunnerJsonTokenKind

comptime _FIXTURE = (
    "src/dotnet/Kamerton.TestSupport/Optimizer/q8-hard-cases.json"
)
comptime _CASE_COUNT = 24
comptime _ENCODE_CASE_COUNT = 18
# One fixture case: each member name with the text of its value, or of each
# entry when the value is an array.
comptime _HardCase = Dict[String, List[String]]


def _fixture_tokens() raises -> List[RunnerJsonToken]:
    var fixture_bytes: List[UInt8]
    with open(Path(_FIXTURE), "r") as handle:
        fixture_bytes = handle.read_bytes()
    try:
        var parser = _JsonParser(fixture_bytes)
        return parser.parse()
    except error:
        raise Error("q8 hard case fixture: " + error.identifier())


def _scalar_text(tokens: List[RunnerJsonToken], offset: Int) raises -> String:
    var kind = tokens[offset].kind()
    if (
        kind != RunnerJsonTokenKind.string
        and kind != RunnerJsonTokenKind.number
    ):
        raise Error("q8 hard case value is not scalar: " + kind.identifier())
    return tokens[offset].text()


def _member_texts(
    tokens: List[RunnerJsonToken], mut offset: Int
) raises -> List[String]:
    var texts = List[String]()
    if tokens[offset].kind() != RunnerJsonTokenKind.array_start:
        texts.append(_scalar_text(tokens, offset))
        offset += 1
        return texts^
    offset += 1
    while tokens[offset].kind() != RunnerJsonTokenKind.array_end:
        texts.append(_scalar_text(tokens, offset))
        offset += 1
    offset += 1
    return texts^


def _fixture_cases() raises -> List[_HardCase]:
    # The parser has checked the whole document, so containers here are closed.
    var tokens = _fixture_tokens()
    var offset = 0
    while offset + 1 < len(tokens) and not (
        tokens[offset].kind() == RunnerJsonTokenKind.member_name
        and tokens[offset].text() == "cases"
        and tokens[offset + 1].kind() == RunnerJsonTokenKind.array_start
    ):
        offset += 1
    if offset + 1 >= len(tokens):
        raise Error("q8 hard case fixture has no cases array")
    offset += 2
    var cases = List[_HardCase]()
    while tokens[offset].kind() == RunnerJsonTokenKind.object_start:
        offset += 1
        var hard_case = _HardCase()
        while tokens[offset].kind() == RunnerJsonTokenKind.member_name:
            var name = tokens[offset].text()
            offset += 1
            hard_case[name] = _member_texts(tokens, offset)
        offset += 1
        cases.append(hard_case^)
    if tokens[offset].kind() != RunnerJsonTokenKind.array_end:
        raise Error("q8 hard case entry is not an object")
    return cases^


def _texts(hard_case: _HardCase, name: String) raises -> List[String]:
    if name not in hard_case:
        raise Error("q8 hard case field missing: " + name)
    return hard_case[name].copy()


def _text(hard_case: _HardCase, name: String) raises -> String:
    var texts = _texts(hard_case, name)
    if len(texts) != 1:
        raise Error("q8 hard case field is not one value: " + name)
    return texts[0]


def _word(text: String) raises -> UInt32:
    # The fixture writes every float32 as its 8-digit hexadecimal bit pattern.
    if text.byte_length() != 8:
        raise Error("q8 hard case word is not 8 hexadecimal digits: " + text)
    return UInt32(atol(text, 16))


def _words(hard_case: _HardCase, name: String) raises -> List[UInt32]:
    var words = List[UInt32]()
    for text in _texts(hard_case, name):
        words.append(_word(text))
    return words^


def _codes(hard_case: _HardCase, name: String) raises -> List[UInt8]:
    var codes = List[UInt8]()
    for text in _texts(hard_case, name):
        var code = atol(text)
        if code < 0 or code > 255:
            raise Error("q8 hard case code is not one byte: " + text)
        codes.append(UInt8(code))
    return codes^


def _kind(hard_case: _HardCase) raises -> OptimizerMomentKind:
    var kind = _text(hard_case, "kind")
    if kind == "signed_first_moment":
        return OptimizerMomentKind.first
    if kind == "unsigned_second_moment":
        return OptimizerMomentKind.second
    raise Error("q8 hard case kind unknown: " + kind)


def _is_encode(hard_case: _HardCase) raises -> Bool:
    var operation = _text(hard_case, "operation")
    if operation != "encode" and operation != "decode":
        raise Error("q8 hard case operation unknown: " + operation)
    return operation == "encode"
