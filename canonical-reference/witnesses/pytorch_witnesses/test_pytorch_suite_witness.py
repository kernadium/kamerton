"""End-to-end checks for the authenticated 12-case PyTorch suite witness."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from witnesses.pytorch_witnesses.pytorch_suite import WitnessSuiteError, load_current_witness_suite
from witnesses.pytorch_witnesses.pytorch_suite_report import (
    PyTorchSuiteWitnessReport,
    encode_witness_report,
)
from witnesses.pytorch_witnesses.pytorch_suite_witness import (
    PyTorchSuiteWitnessError,
    _require_expected_site_closure,
    _write_create_once,
    run_pytorch_suite_witness,
)
from witnesses.pytorch_witnesses.witness_test_support import forbidden_report_keys

_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
_EXPECTED_PHASE_COUNT = 30
_EXPECTED_SITE_COUNT = 548
_EXPECTED_FLOAT32_NONIDENTICAL_SITE_COUNT = "428"


@pytest.fixture(scope="module")
def suite_report() -> PyTorchSuiteWitnessReport:
    return run_pytorch_suite_witness(
        _WORKSPACE_ROOT,
        expected_suite_sha256=load_current_witness_suite(_WORKSPACE_ROOT).suite_manifest_sha256,
    )


class WhenTheAuthenticatedSuiteIsWitnessed:
    def should_cover_all_cases_phases_and_selected_graph_sites(
        self, suite_report: PyTorchSuiteWitnessReport
    ) -> None:
        # Given: the exact current provisional-suite identity
        expected_cases = {
            (roster_id, numeric_mode)
            for roster_id in ("1a", "1b", "1-adv", "2a", "2b", "3")
            for numeric_mode in ("bf16", "fp32")
        }

        # When: both PyTorch arithmetic resolutions evaluate every authenticated phase
        observed_cases = {(phase.roster_id, phase.numeric_mode) for phase in suite_report.phases}

        # Then: SCEN-001 covers three blocks: 12 cases, 30 states, and 548 sites.
        assert observed_cases == expected_cases
        assert len(suite_report.phases) == _EXPECTED_PHASE_COUNT
        assert suite_report.comparison_site_count == _EXPECTED_SITE_COUNT

    def should_match_every_canonical_store_when_binary64_evaluates_the_stored_graph(
        self, suite_report: PyTorchSuiteWitnessReport
    ) -> None:
        # Given: every authenticated forward and backward site from all 30 graph states
        float64_deltas = tuple(
            site.canonical_to_pytorch_float64
            for phase in suite_report.phases
            for site in (*phase.forward_sites, *phase.backward_sites)
        )

        # When: the independent PyTorch graph uses binary64 between the declared stores
        exact_store_count = sum(delta.unequal_storage_value_count == 0 for delta in float64_deltas)

        # Then: all 548 stored tensors corroborate the canonical bytes without an extra boundary.
        assert len(float64_deltas) == _EXPECTED_SITE_COUNT
        assert exact_store_count == _EXPECTED_SITE_COUNT
        assert all(delta.maximum_absolute_delta == 0.0 for delta in float64_deltas)
        assert all(delta.euclidean_delta == 0.0 for delta in float64_deltas)

    def should_retain_finite_three_way_deltas_without_a_judgment_field(
        self, suite_report: PyTorchSuiteWitnessReport
    ) -> None:
        # Given: all stored forward and backward observations from the independent graph
        pairwise_deltas = tuple(
            delta
            for phase in suite_report.phases
            for site in (*phase.forward_sites, *phase.backward_sites)
            for delta in (
                site.canonical_to_pytorch_float32,
                site.canonical_to_pytorch_float64,
                site.pytorch_float32_to_float64,
            )
        )

        # When: the verdict-free report is encoded as canonical JSON
        document = json.loads(encode_witness_report(suite_report))

        # Then: all measurements are finite while TOL-001 remains the sole judgment owner
        assert all(math.isfinite(delta.maximum_absolute_delta) for delta in pairwise_deltas)
        assert all(math.isfinite(delta.euclidean_delta) for delta in pairwise_deltas)
        assert document["nonidentical_site_counts"]["canonical_to_pytorch_float64"] == "0"
        assert (
            document["nonidentical_site_counts"]["canonical_to_pytorch_float32"]
            == _EXPECTED_FLOAT32_NONIDENTICAL_SITE_COUNT
        )
        assert (
            document["nonidentical_site_counts"]["pytorch_float32_to_float64"]
            == _EXPECTED_FLOAT32_NONIDENTICAL_SITE_COUNT
        )
        assert forbidden_report_keys(document) == set()


class WhenTheRequestedSuiteIdentityIsStale:
    def should_refuse_before_any_graph_phase_is_witnessed(self) -> None:
        # Given: a caller pins a suite identity other than the status-bound current suite
        stale_sha256 = "0" * 64

        # When: suite authentication precedes graph evaluation
        # Then: no partial report or retained output is produced
        with pytest.raises(WitnessSuiteError, match="differs from the requested witness input"):
            run_pytorch_suite_witness(
                _WORKSPACE_ROOT,
                expected_suite_sha256=stale_sha256,
            )


class WhenExpectedGraphSitesAreAuthenticated:
    @pytest.mark.parametrize("mutation", ["omission", "extra"], ids=("omission", "extra"))
    def should_refuse_when_expected_records_do_not_close_the_manifest(self, mutation: str) -> None:
        # Given: one authentic phase whose manifest site roster is changed adjacently
        suite = load_current_witness_suite(
            _WORKSPACE_ROOT,
        )
        case = suite.cases[0]
        phase = case.phases[0]
        expected_forward = suite.tensorpack(case.reference(phase.expected_forward_role))
        expected_backward = suite.tensorpack(case.reference(phase.expected_backward_role))
        comparison_sites = case.manifest.comparison_sites
        changed_sites = (
            comparison_sites[1:]
            if mutation == "omission"
            else tuple(sorted((*comparison_sites, "unexpected"), key=str.encode))
        )
        changed_case = replace(
            case,
            manifest=replace(case.manifest, comparison_sites=changed_sites),
        )

        # When: the witness binds expected TensorPack records to that manifest
        # Then: neither an omitted nor an extra authenticated site can yield testimony
        with pytest.raises(PyTorchSuiteWitnessError, match="comparison-site closure"):
            _require_expected_site_closure(changed_case, expected_forward, expected_backward)

    def should_refuse_when_a_site_is_duplicated_across_forward_and_backward(self) -> None:
        # Given: authentic manifest sites but one forward record repeated in backward evidence
        suite = load_current_witness_suite(
            _WORKSPACE_ROOT,
        )
        case = suite.cases[0]
        phase = case.phases[0]
        expected_forward = suite.tensorpack(case.reference(phase.expected_forward_role))
        expected_backward = suite.tensorpack(case.reference(phase.expected_backward_role))
        duplicated_backward = (*expected_backward, expected_forward[0])

        # When: the witness checks the combined forward/backward evidence closure
        # Then: set equality cannot conceal duplicate testimony
        with pytest.raises(PyTorchSuiteWitnessError, match="comparison-site closure"):
            _require_expected_site_closure(case, expected_forward, duplicated_backward)


class WhenWitnessOutputIsRetained:
    def should_preserve_the_first_payload_when_the_output_path_already_exists(
        self, tmp_path: Path
    ) -> None:
        # Given: a create-once output holding the first complete report payload
        output = tmp_path / "nested/report.json"
        _write_create_once(output, b"first")

        # When: a later invocation attempts to reuse the same evidence path
        with pytest.raises(PyTorchSuiteWitnessError, match="already exists"):
            _write_create_once(output, b"replacement")

        # Then: the first retained bytes remain unchanged
        assert output.read_bytes() == b"first"
