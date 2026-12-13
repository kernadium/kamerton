"""Apply existing component/source floors to a complete owning-language projection."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from ..coverage_core import coverage_components, coverage_gate, coverage_source
from ..coverage_core.coverage_language_inputs import read_mojo_admission
from ..coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from ..coverage_evidence.coverage_raw_reuse import CoveragePart
from ..coverage_evidence.coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope
from ..coverage_part_data.python_observations import merge_observations
from ..coverage_part_data.python_parts import require_matching_context
from ..coverage_rust import coverage_rust_partial
from ..gate_registry import load_engine_ids
from .model import Language

_PYTHON_SHARED = frozenset({"canonical_reference", "python_shared"})
_TOOL_SHARED = frozenset(
    {"quality_tools", "build_tools", "smoke_harness", "benchmark_harness", "benchmark_tui"}
)


def _python_sources(
    root: Path, language: Language, decision: Mapping[str, object], engines: Sequence[str]
) -> tuple[coverage_source.CensusFile, ...]:
    production, _tests = coverage_gate.build_census(
        root, decision, root / "spec/source-ownership.json", engines
    )
    allowed = language.component_ids | (
        _TOOL_SHARED if language.language_id == "shared_python_tooling" else _PYTHON_SHARED
    )
    selected = tuple(
        source
        for source in production
        if coverage_components.component_for_source(root, source.path, source.owner) in allowed
    )
    if not selected:
        raise CoverageArtifactError("owning Python language source denominator is empty")
    return selected


def _python_report(
    root: Path, language: Language, parts: Sequence[CoveragePart], decision: Mapping[str, object]
) -> dict[str, object]:
    registered = load_engine_ids(root / "spec/engines.json")
    engines = tuple(identifier for identifier in registered if identifier in language.component_ids)
    sources = _python_sources(root, language, decision, registered)
    require_matching_context(parts)
    reports: list[tuple[Mapping[str, object], Mapping[str, str]]] = []
    for part in parts:
        raw = coverage_gate._mapping(part.projection.get("merged"), "Python part observations")
        hashes = coverage_gate._mapping(part.projection.get("source_sha256"), "Python part sources")
        if any(not isinstance(value, str) for value in hashes.values()):
            raise CoverageArtifactError("Python part source identities are invalid")
        reports.append((raw, cast(Mapping[str, str], hashes)))
    merged = merge_observations(root, reports, sources, engines)
    own = next(part for part in parts if part.part_id == language.part_id)
    canonical = merged
    if language.part_id == "python":
        original = coverage_gate._mapping(
            own.projection.get("canonical_suite"), "canonical invocation"
        )
        files = coverage_gate._mapping(original.get("files"), "canonical files")
        canonical = {**original, "files": {source.path: files[source.path] for source in sources}}
    # This is a scoped language result, not a full report. The component floor judge below
    # receives the unchanged actual decision. An unrelated benchmark scope is not invented
    # in the Python-engine language; the tooling language still judges it from merged hits.
    scope_policy = decision if language.part_id == "tooling" else None
    return dict(
        coverage_gate.evaluate_raw_report(
            root,
            coverage_gate.PythonRawReports(merged, canonical, decision=scope_policy),
            sources,
            engines,
        )
    )


def _native_report(
    root: Path,
    language: Language,
    part: CoveragePart,
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> dict[str, object]:
    rows = part.projection.get("files")
    if not isinstance(rows, list):
        raise CoverageArtifactError("native language projection has no file denominator")
    sources: list[coverage_source.CensusFile] = []
    for value in rows:
        row = coverage_gate._mapping(value, "native projected file")
        relative, owner = row.get("path"), row.get("owner")
        if not isinstance(relative, str) or not isinstance(owner, str):
            raise CoverageArtifactError("native projected source identity is absent")
        content = (root / coverage_gate._contained_relative(relative)).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if row.get("source_sha256") != digest:
            raise CoverageArtifactError("native projected source changed")
        sources.append(coverage_source.CensusFile(relative, len(content), digest, owner))
    allowed = scope.filter_components(language.language_id, language.component_ids)
    engines = tuple(
        identifier
        for identifier in load_engine_ids(root / "spec/engines.json")
        if identifier in allowed
    )
    contribution = coverage_source.part_contribution(part, sources, engines)
    engine_rows, status = coverage_gate._engine_documents(engines, contribution.engine_counts)
    return {
        "status": "passed" if status != "failed" else "failed",
        "files": list(contribution.files),
        "engines": engine_rows,
        "protected_source_subfloors": [],
    }


def judge_language(
    root: Path,
    language: Language,
    parts: Sequence[CoveragePart],
    decision: Mapping[str, object],
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> Mapping[str, object]:
    """All parts supplied here have passed current-input/raw replay authentication."""
    if language.part_id is None:
        if language.language_id == "docs_site":
            return {
                "status": "not_measured",
                "authority": "covered_under_quality_tools_cov_001",
                "registered_coverage_commands": [],
            }
        engines = load_engine_ids(root / "spec/engines.json")
        admission, _measured = read_mojo_admission(root, decision, engines, ())
        if admission is None:
            raise CoverageArtifactError("current Mojo coverage admission is absent")
        return {
            "status": "not_measured",
            "authority": admission,
            "registered_coverage_commands": [],
        }
    own = tuple(part for part in parts if part.part_id == language.part_id)
    if len(own) != 1:
        raise CoverageArtifactError("owning language collector is missing or duplicated")
    if language.part_id in {"python", "tooling"}:
        selected = tuple(part for part in parts if part.part_id in {"python", "tooling"})
        if len({part.part_id for part in selected}) != len(selected):
            raise CoverageArtifactError("Python language collectors are duplicated")
        result = _python_report(root, language, selected, decision)
    else:
        result = _native_report(root, language, own[0], scope=scope)
    deferred = (
        coverage_rust_partial.deferred_shared_components(
            coverage_components.component_counts(
                root, cast(Sequence[Mapping[str, object]], result["files"])
            )
        )
        if scope.rust_engines_for(language.part_id) is not None
        else frozenset()
    )
    coverage_components.verify_component_floors(
        root, decision, result, deferred_components=deferred
    )
    return result
