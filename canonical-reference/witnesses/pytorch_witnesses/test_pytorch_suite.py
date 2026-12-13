"""Contract tests for authenticated provisional-suite access by the PyTorch witness."""

import json
from pathlib import Path

import pytest

from witnesses.pytorch_witnesses.pytorch_suite import WitnessSuiteError, load_current_witness_suite

_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
_EXPECTED_CASE_COUNT = 12
_EXPECTED_PHASE_COUNT = 30
_EXPECTED_TRAINING_ROWS_PER_ROSTER = 8


class WhenTheCurrentSuiteIsLoaded:
    def should_authenticate_all_cases_and_graph_phases_when_the_digest_is_current(self) -> None:
        # Given: the retained provisional suite and its published manifest identity
        status = json.loads((_WORKSPACE_ROOT / "spec/canonical-reference-status.json").read_bytes())
        expected_suite_sha256 = status["suite_manifest"]["sha256"]
        expected_rows = {
            (roster_id, numeric_mode)
            for roster_id in ("1a", "1b", "1-adv", "2a", "2b", "3")
            for numeric_mode in ("bf16", "fp32")
        }

        # When: the witness authenticates the status, suite, case, and configuration closure
        suite = load_current_witness_suite(
            _WORKSPACE_ROOT,
            expected_suite_sha256=expected_suite_sha256,
        )

        # Then: no case or graph-bearing state is omitted from the witness census
        assert suite.suite_id == "mandatory_v1"
        assert suite.suite_manifest_sha256 == expected_suite_sha256
        assert {(case.manifest.roster_id, case.manifest.numeric_mode) for case in suite.cases} == (
            expected_rows
        )
        assert len(suite.cases) == _EXPECTED_CASE_COUNT
        assert suite.phase_count == _EXPECTED_PHASE_COUNT
        assert (
            sum(len(case.phases) for case in suite.cases if case.manifest.roster_id == "2a")
            == _EXPECTED_TRAINING_ROWS_PER_ROSTER
        )

    def should_refuse_before_case_loading_when_the_requested_suite_digest_is_stale(self) -> None:
        # Given: a syntactically valid digest that is not the retained suite identity
        stale_digest = "0" * 64

        # When: the caller binds the witness event to that stale identity
        # Then: refusal occurs before any expected tensor payload is consumed
        with pytest.raises(WitnessSuiteError, match="differs from the requested witness input"):
            load_current_witness_suite(
                _WORKSPACE_ROOT,
                expected_suite_sha256=stale_digest,
            )
