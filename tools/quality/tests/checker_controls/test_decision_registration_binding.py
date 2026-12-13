"""Current decision composition has plain schema checks, not copied policy values."""

from pathlib import Path

from kamerton_quality.decision_contracts.decision_contract_spec import DECISION_IDS
from kamerton_quality.decision_contracts.decision_contracts import validate_bound_repository

_DECISION_COUNT = 8


def test_should_validate_all_decisions_when_candidate_is_frozen() -> None:
    # Given: the complete current protected-decision schema read set.
    root = Path(__file__).resolve().parents[4]
    paths = [root / f"spec/decisions/{name}.json" for name in DECISION_IDS]
    before = {path: path.read_bytes() for path in paths}
    # When: all current decisions are validated without a generated binding artifact.
    result = validate_bound_repository(root)
    # Then: every decision is counted, actual bytes are observed, and no input is changed.
    assert result.candidate_count == len(DECISION_IDS) == _DECISION_COUNT
    assert result.candidate_total_bytes == sum(map(len, before.values()))
    assert {path: path.read_bytes() for path in paths} == before
