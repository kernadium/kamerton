"""Wire-only complete selftest denominator closure; never substitute a partial success."""

from typing import Any

_RESULT_FIELDS = frozenset(
    (
        "fixture_id",
        "comparison_kind",
        "expected_identity",
        "observed_identity",
        "comparison_evidence",
        "verdict",
    )
)


def complete_selftest_rows(
    roster: list[dict[str, Any]], results: tuple[dict[str, Any], ...]
) -> tuple[dict[str, Any], ...]:
    """Wire-only closure: no omitted/extra/duplicate row or no-evidence can become a pass."""
    expected = tuple(row["fixture_id"] for row in roster)
    actual = tuple(row["fixture_id"] for row in results)
    if (
        len(set(actual)) != len(actual)
        or set(actual) != set(expected)
        or len(actual) != len(expected)
    ):
        raise ValueError("private selftest result does not cover its complete declared denominator")
    indexed = {row["fixture_id"]: row for row in results}
    ordered = tuple(indexed[name] for name in expected)
    for declaration, result in zip(roster, ordered, strict=True):
        if (
            set(result) != _RESULT_FIELDS
            or result["comparison_kind"] != declaration["comparison"]["kind"]
        ):
            raise ValueError("private selftest result differs from its closed declared row")
        accepted = (
            ("passed", "failed")
            if result["comparison_kind"] == "exact_bytes"
            else ("pass", "fail", "no_evidence")
        )
        if result["verdict"] not in accepted:
            raise ValueError("private selftest result has a foreign verdict")
    return ordered
