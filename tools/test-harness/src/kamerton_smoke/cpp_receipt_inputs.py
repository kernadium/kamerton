"""Bounded retained-text representation of native compile databases and per-unit evidence."""

from __future__ import annotations

import hashlib
import json
from typing import NoReturn

from kamerton_benchmark.json_structure import MAXIMUM_JSON_BYTES, preflight_json_structure

from .cpp_build_inputs import (
    native_input_errors,
    object_value,
    require_identity,
    retain_text,
    retained_text,
    text_value,
)
from .envelope import DuplicateJsonKeyError, object_without_duplicate_keys
from .source_inputs import SourceInputError

SCHEMA = "kamerton.cpp-compiler-inputs/v2"
_DATABASES = ("compile_commands", "ninja_compile_commands")
# One existing 1MiB retained-text leaf can hold even four-byte UTF-8 characters.
_CHUNK_CHARACTERS = (1 << 20) // 4


def _encoded(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _non_integer(value: str) -> NoReturn:
    raise SourceInputError(f"native unit evidence has a non-integer JSON number: {value}")


def _unit(value: object) -> dict[str, object]:
    document = retained_text(value)
    preflight_json_structure(document, "native unit evidence")
    try:
        loaded: object = json.loads(
            document,
            object_pairs_hook=object_without_duplicate_keys,
            parse_constant=_non_integer,
            parse_float=_non_integer,
        )
    except DuplicateJsonKeyError as error:
        raise SourceInputError("native unit evidence has duplicate JSON keys") from error
    return object_value(loaded)


@native_input_errors
def encode_receipt(receipt: dict[str, object]) -> dict[str, object]:
    """Keep exact raw database bytes while splitting evidence into independently bounded leaves."""
    if receipt.get("schema") != SCHEMA or len(_encoded(receipt)) > MAXIMUM_JSON_BYTES:
        raise SourceInputError("native expanded compiler receipt exceeds its schema or byte bound")
    result = dict(receipt)
    units = receipt["translation_units"]
    if not isinstance(units, list):
        raise SourceInputError("native translation-unit evidence is not an array")
    documents = [_encoded(object_value(unit)).decode("utf-8") for unit in units]
    for document in documents:
        preflight_json_structure(document, "native unit evidence")
    result["translation_units"] = [retain_text(document) for document in documents]
    for name in _DATABASES:
        document = text_value(receipt[name])
        preflight_json_structure(document, "native compile database")
        payload = document.encode("utf-8")
        result[name] = {
            "byte_count": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "chunks": [
                retain_text(document[index : index + _CHUNK_CHARACTERS])
                for index in range(0, len(document), _CHUNK_CHARACTERS)
            ],
        }
    payload = _encoded(result)
    if len(payload) > MAXIMUM_JSON_BYTES:
        raise SourceInputError("native encoded compiler receipt exceeds the JSON byte bound")
    preflight_json_structure(payload.decode("utf-8"), "native compiler receipt")
    return result


def _database(value: object) -> str:
    record = object_value(value)
    if set(record) != {"byte_count", "sha256", "chunks"}:
        raise SourceInputError("retained native compile database fields differ")
    require_identity({name: record[name] for name in ("byte_count", "sha256")})
    chunks = record["chunks"]
    if not isinstance(chunks, list) or not chunks:
        raise SourceInputError("retained native compile database has no chunks")
    document = "".join(retained_text(chunk) for chunk in chunks)
    payload = document.encode("utf-8")
    if (len(payload), hashlib.sha256(payload).hexdigest()) != (
        record["byte_count"],
        record["sha256"],
    ):
        raise SourceInputError("retained native compile database identity differs")
    preflight_json_structure(document, "native compile database")
    return document


@native_input_errors
def decode_receipt(receipt: dict[str, object]) -> dict[str, object]:
    """Refuse inflation before decoding; each unit keeps the ordinary strict JSON bounds."""
    if receipt.get("schema") != SCHEMA:
        raise SourceInputError("native compiler receipt schema differs")
    units = receipt["translation_units"]
    if not isinstance(units, list):
        raise SourceInputError("native translation-unit evidence is not an array")
    retained = [*units]
    for name in _DATABASES:
        chunks = object_value(receipt[name]).get("chunks")
        if not isinstance(chunks, list):
            raise SourceInputError("retained native compile database chunks are malformed")
        retained.extend(chunks)
    # Preserve the old whole-document byte ceiling as an aggregate inflation bound,
    # not one 16MiB allowance per compressed leaf. No unbounded aggregate decode.
    total = 0
    for leaf in retained:
        size = object_value(leaf).get("byte_count")
        if type(size) is not int or size < 0:
            raise SourceInputError("retained compiler output identity is malformed")
        total += size
        if total > MAXIMUM_JSON_BYTES:
            raise SourceInputError("native expanded compiler receipt exceeds the JSON byte bound")
    result = dict(receipt)
    result["translation_units"] = [_unit(unit) for unit in units]
    for name in _DATABASES:
        result[name] = _database(receipt[name])
    if len(_encoded(result)) > MAXIMUM_JSON_BYTES:
        raise SourceInputError("native expanded compiler receipt exceeds the JSON byte bound")
    return result
