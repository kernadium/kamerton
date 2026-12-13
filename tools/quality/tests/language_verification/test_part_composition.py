"""Independent development Python/tooling observations keep the whole floor judgement."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.coverage_core import coverage_gate as gate
from kamerton_quality.coverage_core.coverage_artifacts import PYTHON_CANONICAL_SUITE_RETAINED_NAME
from kamerton_quality.coverage_core.coverage_components import verify_component_floors
from kamerton_quality.coverage_evidence import coverage_evidence
from kamerton_quality.coverage_evidence import coverage_raw_reuse as reuse

from tools.quality.tests.coverage_core.coverage_canonical_suite_support import (
    _census,
    _file,
    _report,
)
from tools.quality.tests.coverage_evidence.test_coverage_part_reuse import (
    _native_projection,
    _part,
    source_repository,
)

__all__ = ["source_repository"]


def _line_observation(covered: bool) -> dict[str, object]:
    return {
        **_file(int(covered), 1),
        "executed_lines": [1] if covered else [],
        "missing_lines": [] if covered else [1],
        "executed_branches": [],
        "missing_branches": [],
    }


def _projection(part: reuse.CoveragePart, value: dict[str, object]) -> reuse.CoveragePart:
    return replace(
        part,
        projection=value,
        projection_sha256=gate.sha256_bytes(gate.canonical_json_bytes(value)),
    )


def _assert_joined_replay(
    path: Path,
    parts: tuple[reuse.CoveragePart, ...],
    request: reuse.PartJoinRequest,
    joined: dict[str, object],
) -> None:
    gate.write_canonical_json(path, joined)
    assert joined["refusals"] == request.refusals
    assert coverage_evidence.verify_part_report(path, parts, request) == joined
    gate.write_canonical_json(path, {**joined, "status": "failed"})
    with pytest.raises(gate.CoverageError, match="differs from projections"):
        coverage_evidence.verify_part_report(path, parts, request)


def test_should_match_whole_generation_when_authenticated_parts_are_joined(
    source_repository: Path, tmp_path: Path
) -> None:
    # Given: Original collector fixtures with exact line observations and native projection.
    python_path = "canonical-reference/src/kamerton_canonical/value.py"
    benchmark_path = "tools/test-harness/src/kamerton_benchmark/value.py"
    sources = {
        "python": _census(source_repository, (python_path, "shared"), (benchmark_path, "shared")),
        "rust": _census(source_repository, ("src/rust/burn/engine.rs", "engine:rust_educational")),
    }
    raw = _report({python_path: _line_observation(True), benchmark_path: _line_observation(True)})
    canonical = _report(
        {python_path: _line_observation(True), benchmark_path: _line_observation(False)}
    )
    hashes = {source.path: source.sha256 for source in sources["python"]}
    python = _projection(
        _part(source_repository, tmp_path / "python.log", "python"),
        {"status": "passed", "merged": raw, "canonical_suite": canonical, "source_sha256": hashes},
    )
    native = _projection(
        _part(source_repository, tmp_path / "native.log"), _native_projection(sources["rust"][0])
    )
    integrity = _part(source_repository, tmp_path / "integrity.log", "integrity")
    tooling = _projection(
        _part(source_repository, tmp_path / "tooling.log", "tooling"),
        {"status": "passed", "merged": raw, "source_sha256": hashes},
    )
    parts = (python, native, integrity, tooling)
    decision = json.loads((source_repository / "spec/decisions/COV-001.json").read_bytes())
    engine_ids = ("rust_educational",)
    request = reuse.PartJoinRequest(
        source_repository,
        {part.part_id: part.input_digests for part in parts},
        {**sources, "integrity": (), "tooling": sources["python"]},
        engine_ids,
        decision,
        {"rust": "consumed input closure changed"},
    )
    # When: Independent current observations use the unchanged full component-floor judge.
    joined = dict(reuse.join_part_reports(parts, request, fresh=frozenset({"rust"})))
    whole = dict(
        gate.evaluate_raw_report(
            source_repository,
            gate.PythonRawReports(raw, canonical, PYTHON_CANONICAL_SUITE_RETAINED_NAME, decision),
            sources["python"],
            engine_ids,
            (reuse.part_contribution(native, sources["rust"], engine_ids),),
        )
    )
    verify_component_floors(source_repository, decision, whole)
    # Then: Counts/floors equal the whole fixture and every genuine original producer remains named.
    assert joined["result"] == whole
    origins = cast(list[dict[str, object]], joined["parts"])
    assert [part["disposition"] for part in origins] == [
        "original_validation",
        "carried",
        "fresh",
        "carried",
    ]
    assert all(
        cast(dict[str, str], part["source_attempt"])["attempt_id"] == "attempt-1"
        for part in origins
    )
    _assert_joined_replay(tmp_path / "joined-report.json", parts, request, joined)
