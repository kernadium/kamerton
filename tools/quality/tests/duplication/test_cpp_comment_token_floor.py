"""C++ scanner agreement and the exact comment-stripped reporting threshold."""

from pathlib import Path

from kamerton_quality.duplication_rules.duplication_filters import cpp_jscpd_code_groups
from kamerton_quality.duplication_rules.duplication_reports import CloneSite


def test_should_keep_primary_and_threshold_sites_when_a_clone_group_is_mixed(
    tmp_path: Path,
) -> None:
    # Given: all lines have plenty of comment tokens; code token counts differ by one.
    lines = ["+" * size + " // " + "word " * 80 for size in (74, 74, 75)]
    (tmp_path / "sample.hpp").write_text("\n".join(lines), encoding="utf-8")
    shared, short, exact = (
        CloneSite("sample.hpp", line, line, 0, len(body)) for line, body in enumerate(lines, 1)
    )
    # When: CPD also reported the first span, but only jscpd reported the other two.
    primary = (frozenset((shared,)),)
    # Then: a group survives only when two independent occurrences still qualify.
    assert cpp_jscpd_code_groups(tmp_path, (frozenset((shared, short, exact)),), primary) == (
        frozenset((shared, exact)),
    )
    assert cpp_jscpd_code_groups(tmp_path, (frozenset((shared, short)),), primary) == ()
