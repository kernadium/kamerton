"""Filesystem controls for the existing two-engine C++ provenance owner join."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_quality.source_ownership import source_ownership
from kamerton_quality.source_ownership.source_ownership import (
    CPP_MULTI_ENGINE_ROOTS,
    SourceOwnershipError,
    load_source_ownership,
    owner_for_path,
)


def _write_cpp_owner_fixture(root: Path) -> None:
    rows = [
        {"path": f"tools/{path}", "owner": "shared"}
        for path in (
            "quality/src/kamerton_quality",
            "test-harness/src/kamerton_benchmark",
            "test-harness/src/kamerton_smoke",
        )
    ]
    for relative, owner in CPP_MULTI_ENGINE_ROOTS:
        directory = root / relative
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "fixture.cpp").write_text("// fixture\n", encoding="utf-8")
        rows.append({"path": relative, "owner": owner})
    registry = root / "spec/source-ownership.json"
    registry.parent.mkdir()
    registry.write_text(
        json.dumps(
            {
                "entries": sorted(rows, key=lambda row: row["path"]),
                "ownership_model": "longest_prefix",
                "revision": 1,
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    "wrong_owner",
    (pytest.param(False, id="right-owner"), pytest.param(True, id="wrong-owner")),
)
def test_should_admit_kokkos_sources_only_when_actual_owner_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong_owner: bool
) -> None:
    # Given: The exact existing C++ roots, real files, and an independently valid registry.
    _write_cpp_owner_fixture(tmp_path)
    if wrong_owner:
        monkeypatch.setattr(
            source_ownership,
            "owner_for_path",
            lambda relative, entries: (
                "shared"
                if relative.startswith("src/cpp/kokkos/source/")
                and any(entry.path.startswith("tools/") for entry in entries)
                else owner_for_path(relative, entries)
            ),
        )
    # When: The cumulative provenance ownership operation is invoked for both engines.
    engine_ids = ("cpp_hip", "cpp_kokkos")
    # Then: A right owner passes; a wrong file owner fails, never an absent-map KeyError.
    if wrong_owner:
        with pytest.raises(SourceOwnershipError, match=r"owner differs: .*kokkos/source"):
            load_source_ownership(tmp_path / "spec/source-ownership.json", engine_ids)
    else:
        load_source_ownership(tmp_path / "spec/source-ownership.json", engine_ids)
