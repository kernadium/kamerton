"""Plain reports retain original producers and actual ordinary duplicate-row wall times."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from ..coverage_core import coverage_gate
from ..coverage_evidence import coverage_raw_reuse
from ..development.development_runtime import RuntimeIdentity
from ..gate_registry import RegistryError, validate_quality_registry
from . import refactoring, state
from .model import Language
from .session import Session


def duplicate_costs(log: Path, decision: Mapping[str, object]) -> Mapping[str, object]:
    execution = coverage_gate._mapping(decision.get("execution"), "execution")
    reuse = coverage_gate._mapping(execution.get("test_reuse"), "test reuse")
    allowed = reuse.get("approved_duplicate_commands")
    if not isinstance(allowed, list):
        raise ValueError("approved duplicate command census is absent")
    keys = {
        (row["component_id"], row["test_command_index"]) for row in allowed if isinstance(row, dict)
    }
    rows = tuple(json.loads(line) for line in log.read_text().splitlines())
    measured = [
        row
        for row in rows
        if row.get("gate_id") == "test"
        and (row.get("component_id"), row.get("command_index")) in keys
    ]
    seconds = [row.get("elapsed_seconds") for row in measured]
    return {
        "rows": measured,
        "elapsed_seconds": sum(value for value in seconds if isinstance(value, (float, int))),
        "timing_complete": all(isinstance(value, (float, int)) for value in seconds),
        # Each approved test that ran again because its covered result could not be reused.
        "reuse_refused": [
            {
                "component_id": row.get("component_id"),
                "command_index": row.get("command_index"),
                "reason": row["reuse_refused"],
            }
            for row in measured
            if "reuse_refused" in row
        ],
    }


@dataclass(frozen=True, slots=True)
class LanguageProof:
    directory: Path
    parts: tuple[coverage_raw_reuse.CoveragePart, ...]
    after: RuntimeIdentity


def producer(
    language: Language, session: Session, proof: LanguageProof, bindings: Mapping[str, object]
) -> Path:
    path = proof.directory / "producer.json"
    coverage_gate.write_canonical_json(
        path,
        {
            "language": language.language_id,
            "source_commit": session.source["KAMERTON_SOURCE_COMMIT"],
            "source_tree": session.source["KAMERTON_SOURCE_TREE"],
            "before": asdict(session.runtime),
            "after": asdict(proof.after),
            **bindings,
        },
    )
    return path


def pass_entry(
    root: Path,
    language: Language,
    session: Session,
    proof: LanguageProof,
) -> Mapping[str, object]:
    if not session.runtime.reusable(language.component_ids):
        raise RegistryError("unrecordable consumed versions cannot be stored as reusable passes")
    components = validate_quality_registry(root / "spec/quality-gates.json", root)
    log = state.record_identity(proof.directory / "ordinary.jsonl")
    enabled = session.collects(language.language_id)
    partial_rust = (
        list(session.coverage_policy.enforced_rust_engines)
        if language.language_id == "rust"
        and session.coverage_policy is not None
        and session.coverage_policy.rust_partial
        else None
    )
    inputs = state.inputs(root, components, language, session.runtime, coverage=enabled)
    parts = [state.part_document(part) for part in proof.parts]
    partial_fields: Mapping[str, object] = (
        {"enforced_rust_engines": partial_rust} if partial_rust is not None else {}
    )
    bindings = {
        "ordinary_log": log,
        "input_digests": inputs,
        "part_ids": [part.part_id for part in proof.parts],
        "parts_sha256": coverage_gate.sha256_bytes(coverage_gate.canonical_json_bytes(parts)),
        **({"coverage_status": refactoring.SUSPENDED} if not enabled else {}),
        **partial_fields,
    }
    return {
        "status": "passed",
        **({"coverage_status": refactoring.SUSPENDED} if not enabled else {}),
        **partial_fields,
        "producer": state.record_identity(producer(language, session, proof, bindings)),
        "ordinary_log": log,
        "input_digests": inputs,
        "coverage_parts": parts,
    }


def unreferenced_attempts(output: Path, passes: Mapping[str, object]) -> tuple[str, ...]:
    """Report retained sibling attempts, never remove historical evidence."""
    referenced = {output}
    for entry in passes.values():
        if isinstance(entry, dict) and isinstance(entry.get("producer"), dict):
            path = Path(str(entry["producer"].get("path", "")))
            referenced.update(path.parents)
    return tuple(
        str(path)
        for path in sorted(output.parent.iterdir())
        if path.is_dir()
        and not path.is_symlink()
        and (path / "report.json").is_file()
        and path not in referenced
    )


def kept_cost(entry: Mapping[str, object], decision: Mapping[str, object]) -> Mapping[str, object]:
    record = cast(Mapping[str, str], entry["ordinary_log"])
    return {
        "disposition": "retained_original_execution",
        **duplicate_costs(Path(record["path"]), decision),
    }
