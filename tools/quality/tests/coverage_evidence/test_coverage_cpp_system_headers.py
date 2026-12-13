"""Non-owned system-header mappings from the paired Kokkos HIP-mode unit (COV-001)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_quality.coverage_core.coverage_source import CensusFile, CoverageCounts
from kamerton_quality.coverage_cpp import coverage_cpp, coverage_cpp_mutations
from kamerton_quality.source_ownership.source_ownership_roots import (
    cpp_system_header_roots,
    is_cpp_system_header,
)

_SOURCE = "src/cpp/contracts/source/fixture.cpp"
_PLACEHOLDER = "src/cpp/contracts/source/outside_placeholder.cpp"
_SOURCE_COUNTS = CoverageCounts(3, 4, 1, 2)


def _parse_with_outside_file(root: Path, filename: str) -> coverage_cpp.CppCoverageReport:
    """Normalize a one-source export that also maps `filename`, counted in the export totals."""

    production = CensusFile(_SOURCE, 1, "0" * 64, "shared")
    census = coverage_cpp.CppCoverageCensus((production,), (), (production,), ())
    rows = ((_SOURCE, _SOURCE_COUNTS), (_PLACEHOLDER, CoverageCounts(1, 2, 1, 2)))
    document = coverage_cpp_mutations.export_document(root, rows)
    cast(list[dict[str, Any]], document["data"])[0]["files"][-1]["filename"] = filename
    return coverage_cpp.parse_llvm_report(document, census, root)


@pytest.mark.parametrize(
    "kind",
    (
        pytest.param("kokkos", id="kokkos"),
        pytest.param("libstdcxx", id="libstdcxx"),
        pytest.param("rocm", id="rocm"),
        pytest.param("rocm-resolved", id="rocm-resolved"),
    ),
)
@pytest.mark.parametrize(
    "ambient_kokkos",
    (
        pytest.param(None, id="kokkos-unset"),
        pytest.param("/custom/kokkos", id="kokkos-relocated"),
    ),
)
def test_should_count_a_system_header_only_in_totals_when_the_paired_hip_unit_maps_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    ambient_kokkos: str | None,
) -> None:
    # Given: an export mapping one authenticated COV-001 system header regardless of ambient env
    if ambient_kokkos is None:
        monkeypatch.delenv("Kokkos_ROOT", raising=False)
    else:
        monkeypatch.setenv("Kokkos_ROOT", ambient_kokkos)
    roots = cpp_system_header_roots()
    kokkos_prefix = next(root for root in roots if "kokkos" in root)
    rocm_prefixes = [root for root in roots if root not in {"/usr/include/", kokkos_prefix}]
    filenames = {
        "kokkos": f"{kokkos_prefix}HIP/Kokkos_HIP.hpp",
        "libstdcxx": "/usr/include/c++/16/bits/stl_vector.h",
        "rocm": f"{rocm_prefixes[0]}hip/hip_runtime_api.h",
        "rocm-resolved": f"{rocm_prefixes[-1]}lib/llvm/include/hip_detail.h",
    }
    filename = filenames[kind]
    # When: the export is normalized against the owned census
    report = _parse_with_outside_file(tmp_path, filename)
    # Then: the owned total and file list are unchanged, and no evidence names the header
    assert report.counts == _SOURCE_COUNTS
    assert [path for path, _counts in report.exported] == [_SOURCE]
    assert filename.encode() not in coverage_cpp.semantic_llvm_report(report)


@pytest.mark.parametrize(
    "filename",
    (
        pytest.param("/elsewhere/include/foreign.hpp", id="foreign-root"),
        pytest.param("/usr/include/../../elsewhere/foreign.hpp", id="traversal-from-system-root"),
    ),
)
def test_should_refuse_an_outside_file_when_it_is_not_a_canonical_system_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    # Given: an export mapping a non-system file even if ambient Kokkos_ROOT points at it
    monkeypatch.setenv("Kokkos_ROOT", "/elsewhere")
    # When: the export is normalized
    with pytest.raises(coverage_cpp.CppCoverageError) as refusal:
        _parse_with_outside_file(tmp_path, filename)
    # Then: the path is refused as nondeterministic
    assert refusal.value.rule_id == "COV001_CPP_NONDETERMINISTIC_PATH"


@pytest.mark.parametrize(
    ("raw_path", "workspace_prefix"),
    (
        pytest.param("/usr/include/repo/src/a.cpp", "/usr/include/repo/", id="owned-under-root"),
        pytest.param(7, "/workspace/", id="not-text"),
        pytest.param("/usr/include//doubled.h", "/workspace/", id="non-canonical"),
        pytest.param("/usr/includes/near-miss.h", "/workspace/", id="root-name-prefix"),
    ),
)
def test_should_not_classify_a_system_header_when_the_path_is_owned_or_not_canonical(
    raw_path: object, workspace_prefix: str
) -> None:
    # Given: a workspace file, a non-text value, a doubled separator or a look-alike root
    # When: the path is classified
    classified = is_cpp_system_header(raw_path, workspace_prefix)
    # Then: it is not a system header, so the strict workspace path rule still applies
    assert not classified
