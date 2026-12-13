"""Independent Python-engine/tooling parts, retaining original collector and source identities."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..coverage_core import coverage_gate, coverage_source
from ..coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from ..development.development_runtime import shared_runtime
from ..gate_registry import load_json_object
from . import records
from .python_observations import merge_observations

if TYPE_CHECKING:
    from ..coverage_evidence.coverage_raw_reuse import CoveragePart


def require_matching_context(parts: Sequence[CoveragePart]) -> None:
    # Each part's own versions are bound by part_inputs/validate_part. Combination requires
    # shared versions to match, not an unrelated engine tool that neither part consumes.
    contexts = tuple(shared_runtime(records.source_proof(part), for_reuse=False) for part in parts)
    if not contexts or any(context != contexts[0] for context in contexts):
        raise CoverageArtifactError("independent Python collector runtime contexts differ")


def replay_python_part(part: CoveragePart, root: Path) -> Mapping[str, object]:
    raw = load_json_object(records.record(part, "raw"))
    census = load_json_object(records.record(part, "census"))
    production = coverage_gate._mapping(census.get("production"), "original Python census")
    inputs = coverage_gate._mapping(census.get("input_digests"), "original census inputs")
    if (
        inputs.get("source_census_sha256")
        != hashlib.sha256(coverage_gate.canonical_json_bytes(production)).hexdigest()
    ):
        raise CoverageArtifactError("original Python source census differs")
    rows = production.get("files")
    if not isinstance(rows, list) or not rows:
        raise CoverageArtifactError("original Python source census is empty")
    hashes: dict[str, str] = {}
    originals: list[coverage_source.CensusFile] = []
    for value in rows:
        row = coverage_gate._mapping(value, "original Python source")
        relative, owner, digest = row.get("path"), row.get("owner"), row.get("sha256")
        if not isinstance(relative, str) or not isinstance(owner, str) or relative in hashes:
            raise CoverageArtifactError("original Python source identity is invalid")
        coverage_gate._contained_relative(relative)
        content = records.historical_bytes(root, part.attempt["source_commit"], relative)
        actual = hashlib.sha256(content).hexdigest()
        if actual != digest or row.get("byte_count") != len(content):
            raise CoverageArtifactError("original Python source differs from its Git producer")
        hashes[relative] = actual
        originals.append(coverage_source.CensusFile(relative, len(content), actual, owner))
    engines = tuple(
        source.owner.removeprefix("engine:")
        for source in originals
        if source.owner.startswith("engine:")
    )
    coverage_gate._normalized_python_files(raw, originals, engines)
    result: dict[str, object] = {"status": "passed", "merged": raw, "source_sha256": hashes}
    if part.part_id == "python":
        canonical = load_json_object(records.record(part, "canonical_raw"))
        coverage_gate._normalized_python_files(canonical, originals, engines)
        result.update(
            canonical_suite=canonical, judged_report="python-canonical-suite-coverage.json"
        )
    return result


def merged_python_parts(
    root: Path,
    parts: Sequence[CoveragePart],
    sources: Sequence[coverage_source.CensusFile],
    engine_ids: Sequence[str],
) -> coverage_gate.PythonRawReports:
    indexed = {part.part_id: part for part in parts}
    if set(indexed) != {"python", "tooling"} or len(parts) != len(indexed):
        raise CoverageArtifactError("independent Python collector census differs")
    require_matching_context(parts)
    reports: list[tuple[Mapping[str, object], Mapping[str, str]]] = []
    for part in parts:
        projection = part.projection
        hashes = coverage_gate._mapping(projection.get("source_sha256"), "Python producer sources")
        if any(not isinstance(value, str) for value in hashes.values()):
            raise CoverageArtifactError("Python producer source hashes are invalid")
        reports.append(
            (
                coverage_gate._mapping(projection.get("merged"), "Python report"),
                cast(Mapping[str, str], hashes),
            )
        )
    merged = merge_observations(root, reports, sources, engine_ids)
    canonical = coverage_gate._mapping(
        indexed["python"].projection.get("canonical_suite"), "canonical invocation"
    )
    return coverage_gate.PythonRawReports(merged, canonical, "python-canonical-suite-coverage.json")
