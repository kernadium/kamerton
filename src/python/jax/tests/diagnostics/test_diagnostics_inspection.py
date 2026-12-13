"""Contract tests for complete JAX-owned raw diagnostic inspection."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticError,
    DiagnosticEvidenceDisposition,
    DiagnosticInspection,
    DiagnosticInspectionRequest,
    DiagnosticNeuronCoordinate,
    DiagnosticNumericKind,
    DiagnosticResetPlanRequest,
    DiagnosticUnavailableReasonCode,
)

from diagnostics.diagnostic_test_support import (
    FixedEngineSnapshot,
    FixedOptimizerSnapshot,
    configuration_sha256,
    diagnostic_configuration,
    metric,
)
from kamerton_jax.diagnostics import (
    inspect,
    propose_reset_plan,
)


class _ReversePolicy:
    policy_identity_sha256 = "c" * 64

    def select(
        self,
        _inspection: DiagnosticInspection,
    ) -> tuple[DiagnosticNeuronCoordinate, ...]:
        return (DiagnosticNeuronCoordinate(0, 1), DiagnosticNeuronCoordinate(0, 0))


class WhenCompleteSameInputEvidenceIsInspected:
    def should_publish_independent_expected_values_when_every_engine_signal_exists(self) -> None:
        # Given: one fixed asymmetric input whose expectations are calculated by hand
        configuration = diagnostic_configuration()
        digest = configuration_sha256(configuration)
        request = DiagnosticInspectionRequest(
            configuration,
            FixedEngineSnapshot(digest),
            FixedOptimizerSnapshot(digest),
        )

        # When: JAX diagnostics evaluates the complete frozen raw registry
        report = inspect(request)

        # Then: all 63 cells are ordered and selected values equal independent expectations
        assert len(report.metrics) == 63
        assert report.metrics[0].subject_id.canonical_identity == "per_neuron:0:0"
        assert report.metrics[-1].subject_id.canonical_identity == "per_layer:1"
        activation = metric(report, "per_neuron:0:0", "per_neuron.activation_statistics")
        assert activation.raw_numbers is not None
        assert tuple(value.number for value in activation.raw_numbers.values) == (
            2.0,
            1.0,
            1.0,
            3.0,
        )
        correlation = metric(
            report,
            "per_neuron:0:0",
            "per_neuron.error_correlation_score",
        )
        assert correlation.raw_numbers is not None
        # Tolerance: population-correlation rounding may differ by one binary64 operation.
        assert abs(correlation.raw_numbers.values[0].number - 1.0) < 1.0e-15
        layer_norm = metric(report, "per_layer:0", "per_layer.activation_norm")
        assert layer_norm.raw_numbers is not None
        assert layer_norm.raw_numbers.values[0].number == 2.5
        weight_norm = metric(report, "per_layer:0", "per_layer.weight_norm")
        assert weight_norm.raw_numbers is not None
        # Tolerance: independent summed-square expectation permits one binary64 ulp.
        assert abs(weight_norm.raw_numbers.values[0].number - math.sqrt(200.0)) < 2.0e-15
        assert len(report.inspection_identity_sha256) == 64

    def should_expose_typed_optimizer_results_when_matching_adamw_state_exists(self) -> None:
        # Given: matching decoded AdamW32 state and a constant nonzero gradient
        configuration = diagnostic_configuration()
        digest = configuration_sha256(configuration)

        # When: optimizer-derived cells are inspected without applying an update
        report = inspect(
            DiagnosticInspectionRequest(
                configuration,
                FixedEngineSnapshot(digest),
                FixedOptimizerSnapshot(digest),
            )
        )

        # Then: update and moment values are observed while non-q8 error is explicit absence
        update = metric(
            report,
            "per_weight_block:0:0",
            "per_weight_block.update_to_weight_ratio",
        )
        assert update.disposition is DiagnosticEvidenceDisposition.OBSERVED
        assert update.raw_numbers is not None
        # Tolerance: configuration values are first materialized to binary32 by the shared codec.
        assert abs(update.raw_numbers.values[0].number - 0.009999999) < 1.0e-8
        moments = metric(
            report,
            "per_weight_block:0:0",
            "per_weight_block.moment_norms",
        )
        assert moments.raw_numbers is not None
        assert all(value.number == 0.0 for value in moments.raw_numbers.values)
        q8 = metric(
            report,
            "per_weight_block:0:0",
            "per_weight_block.quantization_error",
        )
        assert q8.disposition is DiagnosticEvidenceDisposition.NO_EVIDENCE
        assert q8.unavailable_reason is not None
        assert q8.unavailable_reason.value is (
            DiagnosticUnavailableReasonCode.QUANTIZATION_SOURCE_UNAVAILABLE
        )

    def should_compute_round_trip_error_when_hybrid_q8_evidence_exists(self) -> None:
        # Given: one hybrid snapshot whose constant first moment maps exactly to codebook endpoint
        configuration = diagnostic_configuration(optimizer_variant="hybrid_blockwise_adamw8bit")
        digest = configuration_sha256(configuration)
        optimizer = FixedOptimizerSnapshot(
            digest,
            optimizer_variant_id="hybrid_blockwise_adamw8bit",
            uses_blockwise_q8=True,
        )

        # When: the q8 diagnostic simulates its decoded next first-moment round trip
        report = inspect(
            DiagnosticInspectionRequest(
                configuration,
                FixedEngineSnapshot(digest),
                optimizer,
            )
        )

        # Then: exact endpoint encoding has zero normalized round-trip error
        q8 = metric(
            report,
            "per_weight_block:0:0",
            "per_weight_block.quantization_error",
        )
        assert q8.disposition is DiagnosticEvidenceDisposition.OBSERVED
        assert q8.raw_numbers is not None
        assert q8.raw_numbers.values[0].number == 0.0


class WhenDiagnosticEvidenceIsIncompleteOrMismatched:
    def should_retain_complete_cells_when_optimizer_snapshot_is_absent(self) -> None:
        # Given: a graph-only configuration with complete engine evidence
        configuration = diagnostic_configuration(with_optimizer=False)
        digest = configuration_sha256(configuration)

        # When: the snapshot is inspected without optimizer evidence
        report = inspect(DiagnosticInspectionRequest(configuration, FixedEngineSnapshot(digest)))

        # Then: the cell remains present with a typed reason rather than null raw numbers
        update = metric(
            report,
            "per_weight_block:0:0",
            "per_weight_block.update_to_weight_ratio",
        )
        assert update.disposition is DiagnosticEvidenceDisposition.NO_EVIDENCE
        assert update.raw_numbers is None
        assert update.unavailable_reason is not None
        assert (
            update.unavailable_reason.value
            is DiagnosticUnavailableReasonCode.UPDATE_SOURCE_UNAVAILABLE
        )
        assert update.field.components[0].numeric_kind is DiagnosticNumericKind.FINITE_NUMBER

    def should_refuse_before_publication_when_generations_do_not_match(self) -> None:
        # Given: individually well-formed engine and optimizer identities from different generations
        configuration = diagnostic_configuration()
        digest = configuration_sha256(configuration)
        mismatched = FixedOptimizerSnapshot(digest, parameter_generation_id="4" * 64)

        # When: inspect authenticates the two snapshots before evaluating formulas
        # Then: cross-generation evidence is rejected before a report exists
        with pytest.raises(
            DiagnosticError, match="differ in configuration, generation, or variant"
        ):
            inspect(
                DiagnosticInspectionRequest(
                    configuration,
                    FixedEngineSnapshot(digest),
                    mismatched,
                )
            )


class WhenAResetPolicyProposesSelections:
    def should_sort_and_bind_unique_coordinates_when_policy_is_explicit(self) -> None:
        # Given: a complete inspection and caller-owned unsorted policy selection
        configuration = diagnostic_configuration()
        digest = configuration_sha256(configuration)
        inspection = inspect(
            DiagnosticInspectionRequest(configuration, FixedEngineSnapshot(digest))
        )

        # When: advisory planning authenticates and normalizes the policy result
        plan = propose_reset_plan(DiagnosticResetPlanRequest(inspection, _ReversePolicy()))

        # Then: no reset runs and the plan binds ordered inspected coordinates
        assert plan.advisory_only
        assert plan.inspection_identity_sha256 == inspection.inspection_identity_sha256
        assert plan.selections == (
            DiagnosticNeuronCoordinate(0, 0),
            DiagnosticNeuronCoordinate(0, 1),
        )

    def should_refuse_when_claimed_inspection_identity_does_not_bind_metrics(self) -> None:
        # Given: a complete inspection whose immutable metric tuple was replaced without rebinding
        configuration = diagnostic_configuration()
        digest = configuration_sha256(configuration)
        inspected = inspect(DiagnosticInspectionRequest(configuration, FixedEngineSnapshot(digest)))
        forged = replace(inspected, metrics=inspected.metrics[:-1])

        # When: advisory planning authenticates the supplied inspection
        # Then: it refuses before the caller policy can publish a plan under the stale identity
        with pytest.raises(DiagnosticError, match="identity does not match its metrics"):
            propose_reset_plan(DiagnosticResetPlanRequest(forged, _ReversePolicy()))
