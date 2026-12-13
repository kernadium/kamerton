"""Judge completed languages independently, retaining only their genuine successful proofs."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .. import gate_registry
from ..coverage_evidence import coverage_part_replay, coverage_raw_reuse
from ..coverage_evidence.coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope
from ..development.development_runtime import RuntimeIdentity
from . import judgment, refactoring, reporting, session, state
from .model import Language, languages


@dataclass(frozen=True, slots=True)
class Collected:
    language: Language
    directory: Path
    ordinary_passed: bool
    part: coverage_raw_reuse.CoveragePart | None
    errors: tuple[str, ...]
    after: RuntimeIdentity
    ordinary_sha256: str = ""


def judged_parts(
    root: Path,
    row: Collected,
    available: Mapping[str, coverage_raw_reuse.CoveragePart],
    decision: Mapping[str, object],
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> tuple[coverage_raw_reuse.CoveragePart, ...]:
    own = (row.part,) if row.part is not None else ()
    if row.language.part_id is not None and not own:
        raise ValueError("owning language collector failed or is unavailable")
    try:
        result = judgment.judge_language(root, row.language, own, decision, scope=scope)
        if result.get("status") not in {"passed", "not_measured"}:
            raise ValueError("owning language coverage floors failed")
    except ValueError:
        if row.language.part_id not in {"python", "tooling"}:
            raise
        other = "tooling" if row.language.part_id == "python" else "python"
        if other not in available:
            raise
        own = (*own, available[other])
        result = judgment.judge_language(root, row.language, own, decision)
    if result.get("status") not in {"passed", "not_measured"}:
        raise ValueError("language coverage floors failed")
    return own


def _partial_rust_fields(language_id: str, current: session.Session) -> Mapping[str, object]:
    policy = current.coverage_policy
    if language_id != "rust" or policy is None or not policy.rust_partial:
        return {}
    return {
        "enforced_rust_engines": list(policy.enforced_rust_engines),
        "suspended_rust_engines": list(policy.suspended_rust_engines),
        "rust_engine_coverage": policy.rust_engine_coverage(),
    }


def _finish_suspended(
    row: Collected, current: session.Session, result: dict[str, object]
) -> tuple[Mapping[str, object], Mapping[str, object] | None]:
    result.update(coverage_status=refactoring.SUSPENDED, coverage_collected=False)
    if row.part is not None:
        raise ValueError("suspended coverage unexpectedly produced a collector part")
    if row.ordinary_passed and not row.errors:
        result["status"] = "passed"
        if current.runtime.reusable(row.language.component_ids):
            proof = reporting.LanguageProof(row.directory, (), row.after)
            return result, reporting.pass_entry(current.state.root, row.language, current, proof)
        result["retention_unavailable"] = "consumed recorded versions are unavailable"
    return result, None


def finish_one(
    row: Collected,
    available: Mapping[str, coverage_raw_reuse.CoveragePart],
    current: session.Session,
    decision: Mapping[str, object],
    fresh_parts: tuple[coverage_raw_reuse.CoveragePart, ...] = (),
) -> tuple[Mapping[str, object], Mapping[str, object] | None]:
    result: dict[str, object] = {
        "status": "failed",
        "ordinary_passed": row.ordinary_passed,
        "errors": list(row.errors),
    }
    try:
        log = row.directory / "ordinary.jsonl"
        if hashlib.sha256(log.read_bytes()).hexdigest() != row.ordinary_sha256:
            raise ValueError("ordinary language log changed after actual execution")
        if not current.collects(row.language.language_id):
            return _finish_suspended(row, current, result)
        if current.coverage_failure is not None:
            result.update(coverage_status="unavailable", blocked_by=current.coverage_failure)
            return result, None
        result["duplicate_ordinary_cost"] = reporting.duplicate_costs(log, decision)
        if row.part is not None:
            _validate_observed_part(row.part, current, fresh=True)
        parts = judged_parts(
            current.state.root, row, available, decision, scope=current.coverage_scope
        )
        for part in parts:
            if part is not row.part:
                _validate_observed_part(
                    part, current, fresh=any(part is value for value in fresh_parts)
                )
        result["coverage_status"] = "not_measured" if row.language.part_id is None else "passed"
        result.update(_partial_rust_fields(row.language.language_id, current))
        if row.ordinary_passed and not row.errors:
            reusable = _versions_reusable(
                current.state.root,
                row.language,
                parts,
                current.runtime,
                scope=current.coverage_scope,
            )
            if not reusable:
                result["status"] = "passed"
                result["retention_unavailable"] = "consumed recorded versions are unavailable"
                return result, None
            proof = reporting.LanguageProof(row.directory, parts, row.after)
            entry = reporting.pass_entry(current.state.root, row.language, current, proof)
            result["status"] = "passed"
            return result, entry
    except Exception as error:
        result["coverage_error"] = f"{type(error).__name__}: {error}"
    return result, None


def _validate_observed_part(
    part: coverage_raw_reuse.CoveragePart, current: session.Session, *, fresh: bool
) -> None:
    scope = current.coverage_scope
    inputs = coverage_part_replay.part_inputs(
        part,
        current.state.root,
        identity=current.runtime,
        for_reuse=not fresh,
        scope=scope,
    )
    coverage_raw_reuse.validate_part(
        part,
        inputs,
        root=current.state.root,
        current_runtime=current.runtime if fresh else None,
        scope=scope,
    )


def _versions_reusable(
    root: Path,
    language: Language,
    parts: tuple[coverage_raw_reuse.CoveragePart, ...],
    runtime: RuntimeIdentity,
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> bool:
    # Metadata qualification only: all source/raw/command/floor checks have already passed.
    if not runtime.reusable(language.component_ids):
        return False
    components = gate_registry.validate_quality_registry(root / "spec/quality-gates.json", root)
    for part in parts:
        owners = coverage_part_replay.part_owners(part.part_id, components, scope=scope)
        if not runtime.reusable(owners):
            return False
    return True


def finish(
    collected: tuple[Collected, ...],
    kept: Mapping[str, Mapping[str, object]],
    current: session.Session,
    decision: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, Mapping[str, object]]]:
    passes: dict[str, object] = {}
    verdicts: dict[str, Mapping[str, object]] = {}
    available = {row.part.part_id: row.part for row in collected if row.part is not None}
    components = gate_registry.validate_quality_registry(
        current.state.root / "spec/quality-gates.json", current.state.root
    )
    owners = {row.language_id: row for row in languages(components)}
    for name, entry in kept.items():
        try:
            state.validate_pass(
                current.state.root, components, owners[name], entry, current.runtime
            )
            for value in cast(list[object], entry["coverage_parts"]):
                part = state.read_part(value)
                available.setdefault(part.part_id, part)
            verdicts[name] = {
                "status": "retained_pass",
                "original_producer": entry["producer"],
                **(
                    {"coverage_status": refactoring.SUSPENDED, "coverage_collected": False}
                    if not current.collects(name)
                    else {
                        "duplicate_ordinary_cost": reporting.kept_cost(entry, decision),
                        **_partial_rust_fields(name, current),
                    }
                ),
            }
            if current.coverage_failure is not None and current.collects(name):
                verdicts[name] = {
                    **verdicts[name],
                    "coverage_status": "unavailable",
                    "blocked_by": current.coverage_failure,
                }
            passes[name] = entry
        except Exception as error:
            verdicts[name] = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    for row in collected:
        verdicts[row.language.language_id], fresh_entry = finish_one(
            row,
            available,
            current,
            decision,
            fresh_parts=tuple(value.part for value in collected if value.part is not None),
        )
        if fresh_entry is not None:
            passes[row.language.language_id] = fresh_entry
    return passes, verdicts
