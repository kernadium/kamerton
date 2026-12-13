"""Native receipt transport keeps the raw evidence and all existing leaf/aggregate bounds."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import cast

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, parse_json_bytes
from kamerton_smoke.cpp_build_inputs import retain_text
from kamerton_smoke.cpp_receipt_inputs import SCHEMA, decode_receipt, encode_receipt
from kamerton_smoke.source_inputs import SourceInputError


def _receipt() -> dict[str, object]:
    return {
        "schema": SCHEMA,
        "translation_units": [{"source": "source.cpp", "arguments": ["/compiler"]}],
        "compile_commands": '[ { "directory": "/build", "file": "source.cpp" } ]\n',
        "ninja_compile_commands": '[{"directory":"/build","file":"source.cpp"}]\n',
    }


def _read(value: dict[str, object]) -> dict[str, object]:
    payload = json.dumps(value).encode()
    return cast(dict[str, object], parse_json_bytes(payload, "native compiler receipt"))


def test_should_preserve_exact_original_databases_when_native_evidence_is_encoded() -> None:
    # Given: original databases have distinct raw whitespace and per-unit commands.
    original = _receipt()
    # When: the strict ordinary reader admits the compressed on-disk receipt.
    encoded = encode_receipt(original)
    observed = decode_receipt(_read(encoded))
    # Then: complete original text and object meaning survive, not a normalized command subset.
    assert observed == original
    assert encoded["compile_commands"] != encoded["ninja_compile_commands"]


def test_should_bound_separate_units_when_realistic_native_databases_exceed_one_json_leaf() -> None:
    # Given: 600 real-shaped units exceed the old aggregate node and embedded-string limits.
    original = _receipt()
    rows = [
        {"directory": "/repository/build", "file": f"unit{index}.cpp", "command": "p" * 2048}
        for index in range(600)
    ]
    original["compile_commands"] = json.dumps(rows)
    original["ninja_compile_commands"] = json.dumps(rows, separators=(",", ":"))
    original["translation_units"] = [
        {"source": row["file"], "paths": [f"header{index}.hpp" for index in range(200)]}
        for row in rows
    ]
    with pytest.raises(BenchmarkError, match=r"oversized string|too many nodes"):
        _read(original)
    # When: databases are chunked and units are individually bounded using existing retained text.
    encoded = _read(encode_receipt(original))
    # Then: exact complete evidence round-trips through the unchanged ordinary reader limits.
    assert decode_receipt(encoded) == original
    database = cast(dict[str, object], encoded["compile_commands"])
    assert len(cast(list[object], database["chunks"])) > 1


@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("digest", id="digest"),
        pytest.param("size", id="size"),
        pytest.param("encoding", id="encoding"),
        pytest.param("trailing", id="trailing"),
        pytest.param("missing-chunk", id="missing-chunk"),
        pytest.param("extra-field", id="extra-field"),
        pytest.param("schema", id="schema"),
    ],
)
def test_should_refuse_changed_evidence_when_encoded_native_receipts_are_decoded(
    defect: str,
) -> None:
    # Given: a complete encoded receipt with original raw database identity.
    encoded = encode_receipt(_receipt())
    database = cast(dict[str, object], encoded["compile_commands"])
    chunks = cast(list[dict[str, object]], database["chunks"])
    # When: one compressed payload, database binding or transport field changes.
    if defect == "digest":
        database["sha256"] = "0" * 64
    elif defect == "size":
        chunks[0]["byte_count"] = 1 << 21
    elif defect == "encoding":
        chunks[0]["zlib_base64"] = "not-base64"
    elif defect == "trailing":
        chunks[0]["zlib_base64"] = str(chunks[0]["zlib_base64"]) + "AAAA"
    elif defect == "missing-chunk":
        database["chunks"] = []
    elif defect == "extra-field":
        database["unrecorded"] = True
    else:
        encoded["schema"] = "unknown"
    # Then: no coherent-looking receipt can omit, inflate or replace authenticated compiler text.
    with pytest.raises(SourceInputError):
        decode_receipt(encoded)


@pytest.mark.parametrize(
    "boundary",
    [
        pytest.param("unit-bytes", id="unit-bytes"),
        pytest.param("unit-array", id="unit-array"),
        pytest.param("unit-nodes", id="unit-nodes"),
        pytest.param("unit-depth", id="unit-depth"),
        pytest.param("unit-keys", id="unit-keys"),
        pytest.param("unit-number", id="unit-number"),
        pytest.param("total-bytes", id="total-bytes"),
    ],
)
def test_should_keep_existing_resource_limits_when_native_evidence_is_decompressed(
    boundary: str,
) -> None:
    # Given: independently bounded leaves, not a blanket compressed-document exemption.
    encoded = encode_receipt(_receipt())
    # When: a decoded unit or the total inflation exceeds its existing strict bound.
    if boundary == "total-bytes":
        leaf = retain_text(" " * (1 << 20))
        encoded["translation_units"] = [deepcopy(leaf) for _ in range(17)]
    elif boundary == "unit-bytes":
        cast(list[dict[str, object]], encoded["translation_units"])[0]["byte_count"] = 1 << 21
    else:
        documents = {
            "unit-array": '{"values":[' + ",".join("0" for _ in range(4097)) + "]}",
            "unit-nodes": json.dumps({"rows": [[0] * 4096 for _ in range(27)]}),
            "unit-depth": '{"value":' + "[" * 65 + "0" + "]" * 65 + "}",
            "unit-keys": '{"source":"original","source":"replacement"}',
            "unit-number": '{"byte_count":NaN}',
        }
        encoded["translation_units"] = [retain_text(documents[boundary])]
    # Then: parsing is bounded before trusting decompressed evidence, with no raised thresholds.
    with pytest.raises((SourceInputError, BenchmarkError)):
        decode_receipt(encoded)
