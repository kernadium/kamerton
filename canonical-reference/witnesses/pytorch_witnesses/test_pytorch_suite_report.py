"""Focused tests for verdict-free, source-bound PyTorch witness reports."""

import json
import platform
from dataclasses import replace

import numpy as np
import pytest
import torch

from witnesses.pytorch_witnesses.pytorch_environment import (
    WitnessEnvironmentError,
    _initialize_pinned_runtime,
    require_pinned_runtime,
)
from witnesses.pytorch_witnesses.pytorch_suite_report import (
    PyTorchSuiteWitnessReport,
    WitnessPhaseRecord,
    WitnessReportError,
    encode_witness_report,
    site_delta_records,
)
from witnesses.pytorch_witnesses.witness_test_support import forbidden_report_keys

_EXPECTED_FLOAT32_DELTA = 0.25
_EXPECTED_FLOAT64_DELTA = 0.5
_EXPECTED_CROSS_WITNESS_MISMATCHES = 2
_EXPECTED_BFLOAT16_CODE_DISTANCE = 2
_EXPECTED_EUCLIDEAN_DELTA = 5.0


def _complete_phase() -> WitnessPhaseRecord:
    site = site_delta_records(
        {"prediction": np.asarray([1.0], dtype=np.float32)},
        {"prediction": np.asarray([1.0], dtype=np.float32)},
        {"prediction": np.asarray([1.0], dtype=np.float64)},
    )[0]
    return WitnessPhaseRecord(
        case_manifest_sha256="2" * 64,
        roster_id="1a",
        case_id="case",
        variant_id="variant",
        numeric_mode="fp32",
        phase_id="phase00",
        configuration_sha256="3" * 64,
        effective_input_sha256="4" * 64,
        effective_target_sha256="5" * 64,
        starting_parameters_sha256="6" * 64,
        forward_sites=(site,),
        backward_sites=(site,),
    )


class WhenPairwiseDeltasAreRecorded:
    def should_measure_all_three_legs_when_site_closure_and_shapes_match(self) -> None:
        # Given: canonical and two witness legs with one distinct value each
        canonical = {"prediction": np.asarray([1.0, 2.0], dtype=np.float32)}
        float32_leg = {"prediction": np.asarray([1.0, 2.25], dtype=np.float32)}
        float64_leg = {"prediction": np.asarray([0.5, 2.0], dtype=np.float64)}

        # When: the report layer measures the closed site mapping
        observed = site_delta_records(canonical, float32_leg, float64_leg)

        # Then: each independent pairing retains its own distance and mismatch count
        assert len(observed) == 1
        assert (
            observed[0].canonical_to_pytorch_float32.maximum_absolute_delta
            == _EXPECTED_FLOAT32_DELTA
        )
        assert (
            observed[0].canonical_to_pytorch_float64.maximum_absolute_delta
            == _EXPECTED_FLOAT64_DELTA
        )
        assert (
            observed[0].pytorch_float32_to_float64.unequal_storage_value_count
            == _EXPECTED_CROSS_WITNESS_MISMATCHES
        )

    def should_compute_euclidean_delta_without_a_blas_reduction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one exact three-four-five difference vector and a forbidden BLAS route
        canonical = {"prediction": np.asarray([0.0, 0.0], dtype=np.float64)}
        candidate = {"prediction": np.asarray([3.0, 4.0], dtype=np.float64)}

        def fail_if_blas_norm_is_called(*_arguments: object, **_keywords: object) -> None:
            pytest.fail("BLAS norm route was called")

        monkeypatch.setattr(np.linalg, "norm", fail_if_blas_norm_is_called)

        # When: the report measures the pair through its source-bound scalar reduction
        observed = site_delta_records(canonical, candidate, candidate)

        # Then: the Euclidean metric has the exact expected value
        assert observed[0].canonical_to_pytorch_float32.euclidean_delta == _EXPECTED_EUCLIDEAN_DELTA

    def should_refuse_when_a_witness_leg_omits_an_expected_site(self) -> None:
        # Given: one canonical site and one incomplete witness mapping
        canonical = {"prediction": np.asarray([1.0], dtype=np.float32)}

        # When: the report layer checks ordered closure before measuring values
        # Then: no partial comparison record is returned
        with pytest.raises(WitnessReportError, match="different ordered closure"):
            site_delta_records(canonical, {}, canonical)

    def should_measure_bfloat16_code_distance_without_issuing_a_verdict(self) -> None:
        # Given: exact bfloat16 values separated by two representable codes
        canonical = {"prediction": np.asarray([1.0], dtype=np.float32)}
        candidate = {"prediction": np.asarray([1.015625], dtype=np.float32)}

        # When: the report marks that site as bfloat16 storage
        observed = site_delta_records(
            canonical,
            candidate,
            candidate,
            bfloat16_sites=frozenset({"prediction"}),
        )

        # Then: the storage-code delta remains available to the external TOL-001 judge
        assert (
            observed[0].canonical_to_pytorch_float32.maximum_bfloat16_code_distance
            == _EXPECTED_BFLOAT16_CODE_DISTANCE
        )


class WhenTheWitnessReportIsEncoded:
    def should_bind_sources_without_embedding_a_golden_verdict(self) -> None:
        # Given: one complete phase and two differently named source files
        phase = _complete_phase()
        report = PyTorchSuiteWitnessReport(
            suite_id="suite",
            suite_manifest_sha256="1" * 64,
            source_commit="1" * 40,
            source_dirty=True,
            phases=(phase,),
        )

        # When: the testimony is encoded as canonical JSON
        payload = encode_witness_report(report)
        document = json.loads(payload)

        # Then: it binds the exact environment and source closure but owns no judgment field
        assert document["source_commit"] == "1" * 40
        assert document["source_dirty"] is True
        assert document["comparison_site_count"] == "2"
        assert document["artifact_kind"] == "pytorch_suite_witness_v1"
        assert document["contract_id"] == "kamerton:witness_report:1.0"
        assert document["pytorch_environment_id"] == (
            "pytorch_2_15_0_cpu_python_3_14_numpy_2_5_5_single_thread_v1"
        )
        assert document["python_version"] == platform.python_version()
        assert document["cpu_thread_profile"] == {
            "id": "single_thread_reference_v1",
            "intra_op_threads": "1",
            "inter_op_threads": "1",
        }
        assert forbidden_report_keys(document) == set()

    def should_refuse_when_a_complete_report_has_no_phases(self) -> None:
        # Given: source and suite identities without any witnessed phase

        # When: a caller tries to construct complete testimony with zero evidence
        # Then: an empty report cannot be encoded or mistaken for corroboration
        with pytest.raises(WitnessReportError, match="at least one phase"):
            PyTorchSuiteWitnessReport(
                suite_id="suite",
                suite_manifest_sha256="1" * 64,
                source_commit="1" * 40,
                source_dirty=False,
                phases=(),
            )

    @pytest.mark.parametrize("empty_side", ["forward", "backward"], ids=("forward", "backward"))
    def should_refuse_when_any_phase_has_an_empty_evidence_side(self, empty_side: str) -> None:
        # Given: an otherwise complete phase with one evidence side removed
        phase = _complete_phase()
        changed_phase = replace(
            phase,
            forward_sites=() if empty_side == "forward" else phase.forward_sites,
            backward_sites=() if empty_side == "backward" else phase.backward_sites,
        )

        # When: a caller tries to construct complete testimony from that phase
        # Then: one-sided evidence cannot be represented as a complete report
        with pytest.raises(WitnessReportError, match="forward and backward sites"):
            PyTorchSuiteWitnessReport(
                suite_id="suite",
                suite_manifest_sha256="1" * 64,
                source_commit="1" * 40,
                source_dirty=False,
                phases=(changed_phase,),
            )


class WhenTheWitnessThreadProfileIsAdmitted:
    def should_verify_the_initialized_profile_without_resetting_global_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the import-time initializer established the declared thread counts
        assert torch.get_num_threads() == 1
        assert torch.get_num_interop_threads() == 1

        def forbidden_setter(_threads: int) -> None:
            pytest.fail("repeated runtime admission reset global state")

        monkeypatch.setattr(torch, "set_num_threads", forbidden_setter)
        monkeypatch.setattr(torch, "set_num_interop_threads", forbidden_setter)

        # When: a later phase verifies the process identity
        require_pinned_runtime()

        # Then: admission succeeds with the original single-thread profile unchanged
        assert torch.get_num_threads() == 1
        assert torch.get_num_interop_threads() == 1

    @pytest.mark.parametrize(
        "thread_reader",
        ["get_num_threads", "get_num_interop_threads"],
        ids=("intra-op", "inter-op"),
    )
    def should_refuse_thread_drift_without_changing_the_running_profile(
        self, monkeypatch: pytest.MonkeyPatch, thread_reader: str
    ) -> None:
        # Given: a running process reports one changed thread count
        monkeypatch.setattr(torch, thread_reader, lambda: 2)

        def forbidden_setter(_threads: int) -> None:
            pytest.fail("runtime admission changed the running thread profile")

        monkeypatch.setattr(torch, "set_num_threads", forbidden_setter)
        monkeypatch.setattr(torch, "set_num_interop_threads", forbidden_setter)

        # When: admission verifies the already-initialized process
        # Then: it refuses drift rather than repairing global state after work
        with pytest.raises(WitnessEnvironmentError, match="requires intra-op=1 and inter-op=1"):
            require_pinned_runtime()

    def should_surface_interop_initialization_failure_before_changing_intraop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the process refuses inter-op initialization after parallel work
        failure = RuntimeError("parallel work already began")

        def failed_interop_setter(_threads: int) -> None:
            raise failure

        def forbidden_intraop_setter(_threads: int) -> None:
            pytest.fail("intra-op changed after inter-op initialization failed")

        monkeypatch.setattr(torch, "set_num_interop_threads", failed_interop_setter)
        monkeypatch.setattr(torch, "set_num_threads", forbidden_intraop_setter)

        # When: the early initializer cannot establish the complete profile
        with pytest.raises(WitnessEnvironmentError, match="before parallel work") as observed:
            _initialize_pinned_runtime()

        # Then: the original error remains visible and no partial profile is accepted
        assert observed.value.__cause__ is failure
