"""Reader-boundary controls for strict JSON error-cause preservation."""

from __future__ import annotations

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, parse_json_bytes
from kamerton_smoke import cpp_receipt_inputs, source_inputs
from kamerton_smoke.cpp_build_inputs import retain_text
from kamerton_smoke.envelope import DuplicateJsonKeyError, object_without_duplicate_keys
from kamerton_smoke.input_ownership import SourceInputError

_OVERSIZED_INTEGER_DIGITS = 5000


def test_should_preserve_distinct_causes_when_cpp_receipt_unit_reader_rejects_inputs() -> None:
    # Given: retained unit documents with duplicate keys, floats, NaN, and oversized integers.
    duplicate_leaf = retain_text('{"key":1,"key":2}')
    float_leaf = retain_text('{"key":1.5}')
    nan_leaf = retain_text('{"key":NaN}')
    oversized_leaf = retain_text('{"key":' + ("9" * _OVERSIZED_INTEGER_DIGITS) + "}")
    # When: reading each retained unit through the cpp_receipt_inputs reader boundary.
    with pytest.raises(SourceInputError, match="duplicate JSON keys"):
        cpp_receipt_inputs._unit(duplicate_leaf)
    with pytest.raises(SourceInputError, match=r"non-integer JSON number: 1\.5") as float_error:
        cpp_receipt_inputs._unit(float_leaf)
    with pytest.raises(SourceInputError, match="non-integer JSON number: NaN") as nan_error:
        cpp_receipt_inputs._unit(nan_leaf)
    with pytest.raises(ValueError) as oversized_error:
        cpp_receipt_inputs._unit(oversized_leaf)
    # Then: non-integer and integer-limit refusals are never mislabelled as duplicate keys.
    assert "duplicate" not in str(float_error.value)
    assert "duplicate" not in str(nan_error.value)
    assert not isinstance(oversized_error.value, DuplicateJsonKeyError)
    assert "duplicate" not in str(oversized_error.value)


@pytest.mark.parametrize(
    ("payload", "expected_match", "forbidden_word"),
    [
        pytest.param(
            b'{"spec_versions":{"numerics":"v1","numerics":"v2"},'
            b'"file_format_versions":{},"protocol_versions":{}}',
            "duplicate names",
            "malformed",
            id="duplicate-key",
        ),
        pytest.param(
            b'{"spec_versions":{"numerics":'
            + (b"9" * _OVERSIZED_INTEGER_DIGITS)
            + b'},"file_format_versions":{},"protocol_versions":{}}',
            "malformed",
            "duplicate",
            id="oversized-integer",
        ),
        pytest.param(
            b'{"spec_versions":',
            "malformed",
            "duplicate",
            id="truncated-json",
        ),
    ],
)
def test_should_preserve_distinct_causes_when_version_document_reader_rejects_inputs(
    payload: bytes,
    expected_match: str,
    forbidden_word: str,
) -> None:
    # Given: version-document bytes exercising duplicate keys, integer limits, and syntax errors.
    # When: decoding through source_inputs._version_document.
    with pytest.raises(SourceInputError, match=expected_match) as failure:
        source_inputs._version_document(payload)
    # Then: duplicate-key and malformed/decoder errors stay separated by cause.
    assert forbidden_word not in str(failure.value)


def test_should_preserve_distinct_causes_when_benchmark_jsonio_rejects_strict_json_faults() -> None:
    # Given: benchmark JSON payloads with duplicate keys, NaN constants, and overflowing floats.
    with pytest.raises(DuplicateJsonKeyError):
        object_without_duplicate_keys([("field", 1), ("field", 2)])
    # When: decoding each payload through kamerton_benchmark.jsonio.parse_json_bytes.
    with pytest.raises(BenchmarkError, match="duplicate JSON field") as duplicate_error:
        parse_json_bytes(b'{"field":1,"field":2}', "fixture")
    with pytest.raises(BenchmarkError, match="non-finite JSON token") as nan_error:
        parse_json_bytes(b'{"field":NaN}', "fixture")
    with pytest.raises(BenchmarkError, match="non-finite JSON number") as overflow_error:
        parse_json_bytes(b'{"field":1e400}', "fixture")
    # Then: each fault reports BENCH_JSON_INVALID with its own distinct underlying cause.
    assert duplicate_error.value.code == "BENCH_JSON_INVALID"
    assert nan_error.value.code == "BENCH_JSON_INVALID"
    assert overflow_error.value.code == "BENCH_JSON_INVALID"
    assert "duplicate" not in str(nan_error.value)
    assert "duplicate" not in str(overflow_error.value)
