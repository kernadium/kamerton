"""python_triton's hardware-debt registry: measured_for_named_target literals for its device tests.

A hardware-sensitive literal is admitted only as ``measured_for_named_target``: tied to
one named target, a measurement, an owner and an expiry in the hardware-debt registry. The
project has no registry yet, so Triton keeps its entries in ``hardware-debt-registry.json`` with the
PROTOCOL-001 ``measured_for_named_target`` fields (``named_target_id``, ``measurement_id``,
``owner``, ``expiry``, ``hardware_debt_registry_entry``) until a project registry adopts them.
This module parses the file into typed entries, rejects malformed or expired ones with a rule id,
and reconciles a consumer test: its parametrized row ids equal the entry's rows, and it carries
no 32-bit word literal of its own.
"""

from __future__ import annotations

import ast
import io
import json
import re
import tokenize
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

PROJECT: Final = Path(__file__).resolve().parents[2]
REGISTRY_PATH: Final = PROJECT / "hardware-debt-registry.json"
REGISTRY_SCHEMA: Final = "kamerton.python_triton.hardware_debt_registry/v1"
_ENTRY_FIELDS: Final = frozenset(
    {
        "consumer",
        "expiry",
        "hardware_debt_registry_entry",
        "measured_toolchain",
        "measurement_evidence",
        "measurement_id",
        "named_target_id",
        "owner",
        "parameters",
        "provenance_class",
        "rows",
        "target_identity_scheme",
        "what_a_change_means",
    }
)
_ROW_FIELDS: Final = frozenset(
    {"contracted_word", "inputs", "output", "output_index", "strict_word"}
)
_IDENTITY_FIELDS: Final = (
    "hardware_debt_registry_entry",
    "measurement_id",
    "named_target_id",
    "owner",
)
_EXPIRY: Final = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z")
_WORD: Final = re.compile(r"0x[0-9A-F]{8}\Z")
_WORD_LITERAL: Final = re.compile(r"0[xX][0-9A-Fa-f]{8}\Z")


class HardwareDebtRegistryError(ValueError):
    """A registry entry or consumer that breaks one named rule."""

    def __init__(self, rule_id: str, detail: str) -> None:
        super().__init__(f"{rule_id}: {detail}")
        self.rule_id = rule_id


@dataclass(frozen=True, slots=True)
class MeasuredInput:
    """One measured input tensor: its shape and either binary32 words or uint32 values."""

    shape: tuple[int, ...]
    binary32_words: tuple[int, ...] | None
    uint32_values: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class MeasuredRow:
    """One measured input and the words the strict and contracted routes published for it."""

    inputs: Mapping[str, MeasuredInput]
    output: str
    output_index: int
    strict_word: int
    contracted_word: int


@dataclass(frozen=True, slots=True)
class HardwareDebtEntry:
    """One measured_for_named_target entry with its rows."""

    entry_id: str
    named_target_id: str
    measurement_id: str
    owner: str
    expiry: datetime
    measured_toolchain: Mapping[str, str]
    consumer: str
    parameters: Mapping[str, float]
    rows: Mapping[str, MeasuredRow]


def _require(condition: bool, rule_id: str, detail: str) -> None:
    if not condition:
        raise HardwareDebtRegistryError(rule_id, detail)


def _word(value: object, where: str) -> int:
    _require(type(value) is str and _WORD.fullmatch(value) is not None, "HWDEBT_WORD", where)
    return int(cast(str, value), 16)


def _measured_input(value: object, where: str) -> MeasuredInput:
    _require(type(value) is dict, "HWDEBT_ROW", f"{where} is not an object")
    document = cast(dict[str, object], value)
    shape = document.get("shape")
    _require(
        type(shape) is list
        and bool(shape)
        and all(type(item) is int and item > 0 for item in shape),
        "HWDEBT_ROW",
        f"{where}.shape",
    )
    extent = 1
    for dimension in cast(list[int], shape):
        extent *= dimension
    kinds = set(document) - {"shape"}
    _require(kinds in ({"binary32_words"}, {"uint32_values"}), "HWDEBT_ROW", f"{where} fields")
    raw = document.get("binary32_words", document.get("uint32_values"))
    _require(type(raw) is list and len(raw) == extent, "HWDEBT_ROW", f"{where} element count")
    if "binary32_words" in document:
        words = tuple(
            _word(item, f"{where}[{index}]") for index, item in enumerate(cast(list[object], raw))
        )
        return MeasuredInput(tuple(cast(list[int], shape)), words, None)
    values = cast(list[object], raw)
    _require(all(type(item) is int and item >= 0 for item in values), "HWDEBT_ROW", where)
    return MeasuredInput(tuple(cast(list[int], shape)), None, tuple(cast(list[int], values)))


def _row(value: object, where: str) -> MeasuredRow:
    _require(
        type(value) is dict and set(cast(dict[str, object], value)) == _ROW_FIELDS,
        "HWDEBT_ROW",
        where,
    )
    document = cast(dict[str, object], value)
    inputs = document["inputs"]
    _require(type(inputs) is dict and bool(inputs), "HWDEBT_ROW", f"{where}.inputs")
    output, index = document["output"], document["output_index"]
    _require(type(output) is str and bool(output), "HWDEBT_ROW", f"{where}.output")
    _require(type(index) is int and index >= 0, "HWDEBT_ROW", f"{where}.output_index")
    return MeasuredRow(
        {
            name: _measured_input(item, f"{where}.inputs.{name}")
            for name, item in sorted(cast(dict[str, object], inputs).items())
        },
        cast(str, output),
        cast(int, index),
        _word(document["strict_word"], f"{where}.strict_word"),
        _word(document["contracted_word"], f"{where}.contracted_word"),
    )


def _entry(value: object) -> HardwareDebtEntry:
    _require(type(value) is dict, "HWDEBT_FIELDS", "entry is not an object")
    document = cast(dict[str, object], value)
    _require(
        set(document) == _ENTRY_FIELDS, "HWDEBT_FIELDS", str(sorted(set(document) ^ _ENTRY_FIELDS))
    )
    for field in _IDENTITY_FIELDS:
        text = document[field]
        _require(
            type(text) is str and bool(text) and not any(character.isspace() for character in text),
            "HWDEBT_IDENTITY",
            field,
        )
    _require(
        document["provenance_class"] == "measured_for_named_target", "HWDEBT_IDENTITY", "class"
    )
    _require(
        document["target_identity_scheme"] == "torch_gcn_arch_name", "HWDEBT_IDENTITY", "scheme"
    )
    expiry = document["expiry"]
    _require(
        type(expiry) is str and _EXPIRY.fullmatch(expiry) is not None,
        "HWDEBT_EXPIRY_FORMAT",
        str(expiry),
    )
    toolchain, parameters, rows = (
        document["measured_toolchain"],
        document["parameters"],
        document["rows"],
    )
    _require(
        type(toolchain) is dict
        and all(type(item) is str and item for item in cast(dict[str, object], toolchain).values()),
        "HWDEBT_FIELDS",
        "measured_toolchain",
    )
    _require(
        type(parameters) is dict
        and all(type(item) is float for item in cast(dict[str, object], parameters).values()),
        "HWDEBT_FIELDS",
        "parameters",
    )
    _require(type(rows) is dict and bool(rows), "HWDEBT_ROW", "rows")
    entry_id = cast(str, document["hardware_debt_registry_entry"])
    return HardwareDebtEntry(
        entry_id,
        cast(str, document["named_target_id"]),
        cast(str, document["measurement_id"]),
        cast(str, document["owner"]),
        datetime.strptime(cast(str, expiry), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC),
        cast(dict[str, str], toolchain),
        cast(str, document["consumer"]),
        cast(dict[str, float], parameters),
        {
            name: _row(item, f"{entry_id}.rows.{name}")
            for name, item in sorted(cast(dict[str, object], rows).items())
        },
    )


def parse_registry(payload: bytes) -> dict[str, HardwareDebtEntry]:
    """Parse a whole registry; every entry id is unique."""

    document = json.loads(payload)
    _require(
        type(document) is dict and set(document) == {"entries", "schema"}, "HWDEBT_SCHEMA", "fields"
    )
    _require(document["schema"] == REGISTRY_SCHEMA, "HWDEBT_SCHEMA", str(document["schema"]))
    raw_entries = document["entries"]
    _require(type(raw_entries) is list and bool(raw_entries), "HWDEBT_SCHEMA", "entries")
    entries: dict[str, HardwareDebtEntry] = {}
    for raw in raw_entries:
        entry = _entry(raw)
        _require(entry.entry_id not in entries, "HWDEBT_DUPLICATE", entry.entry_id)
        entries[entry.entry_id] = entry
    return entries


def load_hardware_debt_entry(
    entry_id: str, registry_path: Path = REGISTRY_PATH
) -> HardwareDebtEntry:
    """Return one registered entry by its identity."""

    entries = parse_registry(registry_path.read_bytes())
    _require(entry_id in entries, "HWDEBT_UNREGISTERED", entry_id)
    return entries[entry_id]


def require_unexpired(entry: HardwareDebtEntry, now: datetime) -> None:
    """Reject an entry whose expiry instant has passed: renew it by measuring again."""

    _require(
        now < entry.expiry, "HWDEBT_EXPIRED", f"{entry.entry_id} expired {entry.expiry.isoformat()}"
    )


def _consumer_row_ids(tree: ast.Module) -> set[str]:
    row_ids: set[str] = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "param"
        ):
            continue
        identifier = next((item.value for item in node.keywords if item.arg == "id"), None)
        if isinstance(identifier, ast.Constant) and isinstance(identifier.value, str):
            row_ids.add(identifier.value)
    return row_ids


def reconcile_consumer(entry: HardwareDebtEntry, source: str) -> None:
    """Require the consumer's row ids to equal the entry's rows and no word literal of its own."""

    row_ids = _consumer_row_ids(ast.parse(source))
    _require(
        row_ids == set(entry.rows), "HWDEBT_CONSUMER_ROWS", str(sorted(row_ids ^ set(entry.rows)))
    )
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        _require(
            token.type != tokenize.NUMBER or _WORD_LITERAL.fullmatch(token.string) is None,
            "HWDEBT_CONSUMER_LITERAL",
            f"line {token.start[0]}: {token.string}",
        )


__all__ = [
    "PROJECT",
    "REGISTRY_PATH",
    "REGISTRY_SCHEMA",
    "HardwareDebtEntry",
    "HardwareDebtRegistryError",
    "MeasuredInput",
    "MeasuredRow",
    "load_hardware_debt_entry",
    "parse_registry",
    "reconcile_consumer",
    "require_unexpired",
]
