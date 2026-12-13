"""Fail-closed registry of per-engine design reasons under the we_own_the_maths rule."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
    validate_relative_path,
)

DESIGN_REASONS_SCHEMA = "kamerton.engine-design-reasons/v1"
DESIGN_REASONS_PATH = Path("benchmarks/engine-design-reasons.json")
OWNERSHIP_RULE = "we_own_the_maths"
_ENGINES_REGISTRY_PATH = Path("spec/engines.json")
_BACKWARD_MODES = frozenset({"framework_autodiff", "handwritten_backward"})
_DOCUMENT_FIELDS = frozenset({"schema", "ownership_rule", "engines"})
_ENTRY_FIELDS = frozenset(
    {
        "engine_id",
        "backward_mode",
        "backward_reason",
        "source_files",
        "unused_framework_features",
    }
)
_FEATURE_FIELDS = frozenset({"feature", "reason"})


def _registered_engine_ids(root: Path) -> frozenset[str]:
    registry = load_json(root / _ENGINES_REGISTRY_PATH, "engine registry")
    entries = require_array(registry.get("engines"), "registered engines")
    ids: list[str] = []
    for item in entries:
        row = require_object(item, "registered engine")
        ids.append(require_string(row.get("engine_id"), "registered engine_id"))
    return frozenset(ids)


def _validate_source_files(raw: JsonValue, engine_id: str) -> list[JsonValue]:
    paths: list[str] = []
    for item in require_array(raw, f"{engine_id} source_files"):
        relative = validate_relative_path(
            require_string(item, f"{engine_id} source_files entry"),
            f"{engine_id} source_files",
        )
        paths.append(relative)
    if not paths:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_REASONS",
            f"source_files must name at least one file for {engine_id}",
        )
    if len(paths) != len(set(paths)):
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_REASONS",
            f"duplicate source_files entry for {engine_id}",
        )
    if paths != sorted(paths):
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_REASONS",
            f"source_files must be sorted for {engine_id}",
        )
    return list(paths)


def _validate_unused_features(raw: JsonValue, engine_id: str) -> list[JsonValue]:
    features: list[JsonValue] = []
    seen: set[str] = set()
    for item in require_array(raw, f"{engine_id} unused_framework_features"):
        entry = require_object(item, f"{engine_id} unused framework feature")
        require_exact_fields(entry, _FEATURE_FIELDS, f"{engine_id} unused framework feature")
        name = require_string(entry["feature"], f"{engine_id} feature")
        reason = require_string(entry["reason"], f"{engine_id} feature reason")
        if name in seen:
            raise BenchmarkError(
                "BENCH_FAIR_COMPARISON_REASONS",
                f"duplicate unused framework feature {name!r} for {engine_id}",
            )
        seen.add(name)
        features.append({"feature": name, "reason": reason})
    return features


def _validate_engine_entry(item: JsonValue) -> tuple[str, JsonObject]:
    entry = require_object(item, "engine design reason")
    require_exact_fields(entry, _ENTRY_FIELDS, "engine design reason")
    engine_id = require_string(entry["engine_id"], "engine_id")
    mode = require_string(entry["backward_mode"], f"{engine_id} backward_mode")
    if mode not in _BACKWARD_MODES:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_REASONS",
            f"invalid backward_mode {mode!r} for {engine_id}",
        )
    backward_reason = require_string(entry["backward_reason"], f"{engine_id} backward_reason")
    source_files = _validate_source_files(entry["source_files"], engine_id)
    features = _validate_unused_features(entry["unused_framework_features"], engine_id)
    return engine_id, {
        "engine_id": engine_id,
        "backward_mode": mode,
        "backward_reason": backward_reason,
        "source_files": source_files,
        "unused_framework_features": features,
    }


def load_engine_design_reasons(root: Path) -> dict[str, JsonObject]:
    """Load and validate every registered engine's stated design reasons."""
    document = load_json(root / DESIGN_REASONS_PATH, "engine design reasons")
    require_exact_fields(document, _DOCUMENT_FIELDS, "engine design reasons")
    if document["schema"] != DESIGN_REASONS_SCHEMA:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_REASONS", "unsupported engine design reasons schema"
        )
    if document["ownership_rule"] != OWNERSHIP_RULE:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_REASONS",
            f"ownership_rule must be {OWNERSHIP_RULE!r}",
        )
    rows = require_array(document["engines"], "engine design reason entries")
    by_engine: dict[str, JsonObject] = {}
    ordered_ids: list[str] = []
    for item in rows:
        engine_id, validated = _validate_engine_entry(item)
        if engine_id in by_engine:
            raise BenchmarkError(
                "BENCH_FAIR_COMPARISON_REASONS", f"duplicate design reason for {engine_id}"
            )
        ordered_ids.append(engine_id)
        by_engine[engine_id] = validated
    if ordered_ids != sorted(ordered_ids):
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_REASONS", "engine design reasons must be sorted by engine_id"
        )
    registered = _registered_engine_ids(root)
    missing = sorted(registered - set(by_engine))
    extra = sorted(set(by_engine) - registered)
    if missing or extra:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_REASONS",
            f"engine design reasons differ from spec/engines.json "
            f"(missing={missing}, extra={extra})",
        )
    return by_engine


def design_reason_from_mapping(reasons: Mapping[str, JsonObject], engine_id: str) -> JsonObject:
    """Return one registered engine's design-reason record from a preloaded registry."""
    if engine_id not in reasons:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_REASONS", f"no design reason registered for {engine_id}"
        )
    return reasons[engine_id]


__all__ = [
    "DESIGN_REASONS_PATH",
    "DESIGN_REASONS_SCHEMA",
    "OWNERSHIP_RULE",
    "design_reason_from_mapping",
    "load_engine_design_reasons",
]
