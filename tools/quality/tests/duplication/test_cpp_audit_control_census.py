"""The copy gate exempts exact audit inputs, not a directory or basename."""

from kamerton_quality.duplication import _source_paths
from kamerton_quality.source_audit import source_audit_cpp

_EXPECTED_CONTROL_PATHS = (
    "src/cpp/test/source_budget_control.cpp",
    "src/cpp/test/control_statement_violation.cpp",
)


def test_should_pin_audit_control_paths_when_checking_cpp_census_exclusion() -> None:
    # Given: the two deliberate C++ source-audit negative-control fixtures.
    # When: the copy gate imports the audit's control-path list.
    # Then: the excluded list stays pinned to those exact two files and nothing wider.
    assert source_audit_cpp.CONTROL_PATHS == _EXPECTED_CONTROL_PATHS


def test_should_keep_adjacent_cpp_files_when_excluding_negative_controls() -> None:
    # Given: the two deliberate violations and ordinary sources with similar names.
    sources = (
        *_EXPECTED_CONTROL_PATHS,
        "src/cpp/test/ordinary.cpp",
        "src/cpp/hip/source_budget_control.cpp",
    )
    # When: the same input selector used by both scanners constructs the C++ census.
    selected = _source_paths(b"\0".join(path.encode() for path in sources))
    # Then: only the precise negative controls disappear.
    assert selected["cpp"] == tuple(sorted(sources[2:]))
