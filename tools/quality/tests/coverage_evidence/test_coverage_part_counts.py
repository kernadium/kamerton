"""Part joins consume the exact canonical renderer and validate redundant unit arithmetic."""

from __future__ import annotations

import pytest
from kamerton_quality.coverage_core.coverage_source import CoverageCounts, counts_document
from kamerton_quality.coverage_evidence import coverage_raw_reuse as reuse
from kamerton_quality.coverage_evidence.coverage_raw_bindings import CoverageArtifactError

_KEYS = tuple(counts_document(CoverageCounts(0, 0, 0, 0)))


@pytest.mark.parametrize(
    "counts",
    (CoverageCounts(0, 0, 0, 0), CoverageCounts(2, 3, 1, 4), CoverageCounts(5, 5, 7, 7)),
    ids=("empty", "partial", "complete"),
)
def test_should_roundtrip_exact_canonical_counts_when_production_renderer_supplies_a_row(
    counts: CoverageCounts,
) -> None:
    # Given: The real renderer used by every native collector's canonical projection.
    document = counts_document(counts)
    assert set(document) == set(_KEYS)
    # When: The actual part-join parser consumes its complete six-field document.
    observed = reuse._part_counts(document)
    # Then: Primitives and redundant totals roundtrip without dropping any rendered field.
    assert observed == counts and counts_document(observed) == document


@pytest.mark.parametrize(
    "key",
    (*_KEYS, "unknown"),
    ids=(
        "covered-branches",
        "covered-statements",
        "covered-units",
        "total-branches",
        "total-statements",
        "total-units",
        "unknown",
    ),
)
def test_should_refuse_counts_when_canonical_keys_are_missing_or_unknown(key: str) -> None:
    # Given: One exact canonical document, not a hand-built four-field substitute.
    document = counts_document(CoverageCounts(2, 3, 1, 4))
    # When: One field is removed or a neighboring field is planted.
    if key == "unknown":
        document[key] = 0
    else:
        del document[key]
    # Then: A join refuses missing primitives/totals and arbitrary additional fields alike.
    with pytest.raises(CoverageArtifactError, match="counts are incomplete"):
        reuse._part_counts(document)


@pytest.mark.parametrize(
    "key",
    _KEYS,
    ids=(
        "covered-branches",
        "covered-statements",
        "covered-units",
        "total-branches",
        "total-statements",
        "total-units",
    ),
)
@pytest.mark.parametrize(
    "value",
    (-1, True, False, 1.0, "1", None),
    ids=("negative", "true", "false", "float", "string", "null"),
)
def test_should_refuse_counts_when_any_field_is_not_a_nonnegative_exact_integer(
    key: str,
    value: object,
) -> None:
    # Given: Canonical primitive and redundant count fields all begin as valid integers.
    document: dict[str, object] = dict(counts_document(CoverageCounts(2, 3, 1, 4)))
    # When: Any of the six values is replaced, including booleans masquerading as integers.
    document[key] = value
    # Then: Validation rejects it before trusting primitive arithmetic or redundant totals.
    with pytest.raises(CoverageArtifactError, match="counts are invalid"):
        reuse._part_counts(document)


@pytest.mark.parametrize(
    "counts",
    (CoverageCounts(4, 3, 1, 4), CoverageCounts(2, 3, 5, 4)),
    ids=("statements", "branches"),
)
def test_should_refuse_counts_when_covered_primitives_exceed_their_denominators(
    counts: CoverageCounts,
) -> None:
    # Given: The real renderer preserves an intentionally invalid covered primitive.
    document = counts_document(counts)
    # When: Its redundant unit totals still agree, so they cannot conceal that violation.
    assert document["covered_units"] == counts.covered_units
    # Then: Each primitive's covered<=total invariant remains mandatory.
    with pytest.raises(CoverageArtifactError, match="exceed denominator"):
        reuse._part_counts(document)


@pytest.mark.parametrize(
    "key", ("covered_units", "total_units"), ids=("covered-units", "total-units")
)
def test_should_refuse_counts_when_redundant_unit_totals_disagree(key: str) -> None:
    # Given: Four valid primitives and the canonical totals they imply.
    document = counts_document(CoverageCounts(2, 3, 1, 4))
    # When: A redundant total alone is changed to another nonnegative integer.
    document[key] += 1
    # Then: A join verifies, rather than ignores or recomputes away, the supplied total.
    with pytest.raises(CoverageArtifactError, match="unit totals differ"):
        reuse._part_counts(document)


@pytest.mark.parametrize(
    "value", (None, [], "counts", 0, True), ids=("null", "array", "string", "integer", "boolean")
)
def test_should_refuse_counts_when_input_is_not_a_json_object(value: object) -> None:
    # Given: A nonobject cannot represent the canonical six-field renderer output.
    # When: The actual part parser receives it at the join boundary.
    # Then: It fails closed without inventing missing counts.
    with pytest.raises(CoverageArtifactError, match="counts are incomplete"):
        reuse._part_counts(value)
