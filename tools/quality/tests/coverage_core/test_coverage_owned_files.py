"""Behaviour of the per-language owned-file projection shared by every native contribution."""

from __future__ import annotations

import pytest
from kamerton_quality.coverage_core.coverage_source import (
    CensusFile,
    CoverageCounts,
    counts_document,
    project_owned_files,
)


class _UnknownOwnerError(ValueError):
    """Stand-in for a language adapter's own missing-source error."""


def test_should_add_counts_to_engine_owners_when_files_are_projected() -> None:
    # Given: one shared file and two files of one registered engine
    shared = CensusFile("src/shared.cpp", 1, "0" * 64, "shared")
    engine = CensusFile("src/engine/one.cpp", 1, "0" * 64, "engine:cpp_hip")
    other = CensusFile("src/engine/two.cpp", 1, "0" * 64, "engine:cpp_hip")
    counts = CoverageCounts(1, 2, 0, 1)

    # When: the reported files are projected for two registered engines
    projection = project_owned_files(
        ((shared, counts), (engine, counts), (other, counts)),
        ("cpp_hip", "cpp_kokkos"),
        _UnknownOwnerError,
    )

    # Then: only engine-owned counts reach the engines, and every file keeps its row and owner
    assert projection.engine_counts == {
        "cpp_hip": counts + counts,
        "cpp_kokkos": CoverageCounts(0, 0, 0, 0),
    }
    assert projection.owners == ("shared", "engine:cpp_hip", "engine:cpp_hip")
    assert projection.files == tuple(
        {"counts": counts_document(counts), "owner": source.owner, "path": source.path}
        for source in (shared, engine, other)
    )


def test_should_raise_the_language_error_when_an_engine_owner_is_unregistered() -> None:
    # Given: a file owned by an engine outside the registered engine list
    stray = CensusFile("src/engine/stray.rs", 1, "0" * 64, "engine:unregistered")

    # When: the file is projected
    with pytest.raises(_UnknownOwnerError, match=r"^engine:unregistered$"):
        # Then: the caller's own error type carries the refusal and no counts are returned
        project_owned_files(
            ((stray, CoverageCounts(1, 1, 0, 0)),), ("rust_burn",), _UnknownOwnerError
        )
