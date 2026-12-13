"""Unsupported execution-record schemas cannot prove collector completion."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from kamerton_quality.coverage_core.coverage_gate import write_canonical_json
from kamerton_quality.coverage_evidence import coverage_part_replay as replay
from kamerton_quality.coverage_evidence.coverage_raw_bindings import CoverageArtifactError

from tools.quality.tests.coverage_evidence.test_coverage_part_raw_authentication import (
    _RUNTIME,
    _native_part,
)


@pytest.mark.parametrize(
    "unsupported_schema",
    (None, "unknown-execution-record/v1"),
    ids=("absent-schema", "unknown-schema"),
)
def test_should_refuse_unsupported_records_even_when_their_bytes_are_authenticated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsupported_schema: str | None
) -> None:
    # Given: genuine current raw/command controls, but only an unsupported before record.
    part = _native_part(tmp_path, monkeypatch)
    assert replay.authenticated_commands(part) == part.commands
    before = Path(part.records["before"])
    payload: dict[str, object] = {
        "full_run_before": {
            "identity": asdict(_RUNTIME),
            "source_commit": part.attempt["source_commit"],
            "source_tree": part.attempt["source_tree"],
        }
    }
    if unsupported_schema is not None:
        payload["schema"] = unsupported_schema
    write_canonical_json(before, payload)
    part = replace(
        part,
        artifacts={
            **part.artifacts,
            before.as_posix(): hashlib.sha256(before.read_bytes()).hexdigest(),
        },
    )
    # When: the record hash matches, so a stale checksum cannot explain the refusal.
    # Then: an unsupported schema still cannot prove current collector completion.
    with pytest.raises(CoverageArtifactError, match="current collector execution record"):
        replay.authenticated_commands(part)
