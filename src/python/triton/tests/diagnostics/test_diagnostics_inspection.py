"""Given/When/Then tests for python_triton-owned raw diagnostic reductions."""

from __future__ import annotations

import struct

import pytest
from kamerton_python_shared.diagnostics import raw as shared_diagnostics
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticError,
    DiagnosticEvidenceDisposition,
    DiagnosticInspection,
    DiagnosticLevel,
    DiagnosticMetric,
    DiagnosticNeuronCoordinate,
    DiagnosticNumericSeries,
    DiagnosticResetPlanRequest,
)
from kamerton_python_shared.diagnostics.raw import contracts as family_contracts
from kamerton_python_shared.diagnostics.raw.contracts import DiagnosticSubjectId
from kamerton_python_shared.diagnostics.raw.reductions import ordered_error_correlation

from kamerton_triton.configuration import LossIdentity
from kamerton_triton.diagnostics import (
    inspect,
    propose_reset_plan,
    validate_completed_reset,
)
from tests.diagnostics.diagnostic_inspection_test_support import (
    ENGINE_SNAPSHOT_SHA256,
    inspection_request,
)


def _metric(
    inspection: DiagnosticInspection, subject: DiagnosticSubjectId, suffix: str
) -> DiagnosticMetric:
    matches = [
        metric
        for metric in inspection.metrics
        if metric.subject_id == subject and metric.field.field_id.endswith(f".{suffix}")
    ]
    assert len(matches) == 1
    return matches[0]


def _number_bits(metric: DiagnosticMetric) -> tuple[int, ...]:
    assert metric.disposition is DiagnosticEvidenceDisposition.OBSERVED
    assert metric.raw_numbers is not None
    return tuple(
        struct.unpack("<Q", struct.pack("<d", value.number))[0]
        for value in metric.raw_numbers.values
    )


class _ReversePolicy:
    policy_identity_sha256 = "c" * 64

    def select(self, _inspection: DiagnosticInspection) -> tuple[DiagnosticNeuronCoordinate, ...]:
        return (DiagnosticNeuronCoordinate(0, 1), DiagnosticNeuronCoordinate(0, 0))


class WhenAuthenticatedSnapshotsAreInspected:
    @pytest.mark.parametrize(
        ("loss_identity", "correlation_bits"),
        (
            (LossIdentity.MEAN_SQUARED_ERROR, 0x3FE9_2492_4924_924A),
            (LossIdentity.SOFTMAX_CROSS_ENTROPY, 0x3FC2_4924_9249_2493),
        ),
        ids=("mean-squared-error", "softmax-cross-entropy"),
    )
    def should_match_fixed_formula_bits_when_nontrivial_values_are_reduced(
        self, loss_identity: LossIdentity, correlation_bits: int
    ) -> None:
        # Given: asymmetric batch, parameter, gradient, and AdamW snapshot values
        request = inspection_request(loss_identity)
        first_neuron = DiagnosticSubjectId(DiagnosticLevel.PER_NEURON, 0, 0)
        first_weight = DiagnosticSubjectId(DiagnosticLevel.PER_WEIGHT_BLOCK, 0, 0)

        # When: the full registered report is reduced in Triton's declared left-to-right order
        result = inspect(request)

        # Then: independent fixed binary64 answers and provenance bind the report
        assert _number_bits(_metric(result, first_neuron, "activation_statistics")) == (
            0x3FF5_5555_5555_5555,
            0x3FF3_F49C_0B9A_D4DC,
            0,
            0x4008_0000_0000_0000,
        )
        assert _number_bits(_metric(result, first_neuron, "error_correlation_score")) == (
            correlation_bits,
        )
        assert _number_bits(_metric(result, first_weight, "absolute_mean")) == (
            0x3FFC_0000_0000_0000,
            0x3FF0_0000_0000_0000,
        )
        assert _number_bits(_metric(result, first_weight, "moment_norms")) == (
            0x4008_0000_0000_0000,
            0x4010_0000_0000_0000,
        )
        quantization = _metric(result, first_weight, "quantization_error")
        assert quantization.disposition is DiagnosticEvidenceDisposition.NO_EVIDENCE
        absolute = _metric(result, first_weight, "absolute_mean")
        assert absolute.provenance is not None
        assert absolute.provenance.identity_sha256 == ENGINE_SNAPSHOT_SHA256
        assert len(result.metrics) == 63

    def should_refuse_mixed_generations_when_optimizer_snapshot_is_rebound(self) -> None:
        # Given: one valid request with an optimizer generation relabeled independently
        request = inspection_request()
        optimizer = request.optimizer_snapshot
        assert optimizer is not None
        other_generation = "d" * 64
        object.__setattr__(optimizer, "parameter_generation_id", other_generation)

        # When: inspect authenticates the shared generation before any formula executes
        with pytest.raises(
            DiagnosticError, match="differ in configuration, generation, or variant"
        ):
            inspect(request)

        # Then: no cross-generation report was returned
        assert optimizer.parameter_generation_id == other_generation

    def should_preserve_declared_order_when_float_sum_would_compensate(self) -> None:
        # Given: values whose CPython sum differs from sequential binary64 addition
        activation = DiagnosticNumericSeries((1.0e16, 3.0, -1.0))
        losses = DiagnosticNumericSeries((0.0, 2.0, 1.0e8))

        # When: the Triton diagnostic correlation follows its declared left-to-right reduction
        observed = ordered_error_correlation(activation.values, losses.values)

        # Then: the fixed .NET-compatible bit image excludes compensated host summation
        assert struct.unpack("<Q", struct.pack("<d", observed))[0] == 0x3FE0_0000_080D_9599


class WhenAResetPolicyProposesSelections:
    def should_sort_and_bind_unique_coordinates_when_policy_is_explicit(self) -> None:
        # Given: a substantive inspection and caller-owned unsorted reset policy
        inspection = inspect(inspection_request())

        # When: advisory planning validates the policy output
        plan = propose_reset_plan(DiagnosticResetPlanRequest(inspection, _ReversePolicy()))

        # Then: the immutable plan is sorted, identity-bound, and remains advisory
        assert plan.advisory_only
        assert plan.inspection_identity_sha256 == inspection.inspection_identity_sha256
        assert plan.selections == (
            DiagnosticNeuronCoordinate(0, 0),
            DiagnosticNeuronCoordinate(0, 1),
        )


class WhenFamilyDiagnosticRecordsAreConsumed:
    def should_use_one_record_owner_without_changing_public_schema_refusals(self) -> None:
        # Given: the actual field of a substantive authenticated inspection.
        metric = inspect(inspection_request()).metrics[0]
        component = metric.field.components[0]
        # When: Triton exposes the family-owned operations directly.
        raw = family_contracts.DiagnosticRawNumbers.create(
            metric.field,
            tuple(family_contracts.DiagnosticRawValue.finite(0.0) for _ in metric.field.components),
        )
        # Then: operations and DTO ownership come directly from the shared diagnostics owner.
        assert inspect is shared_diagnostics.inspect
        assert propose_reset_plan is shared_diagnostics.propose_reset_plan
        assert validate_completed_reset is shared_diagnostics.validate_completed_reset
        assert type(raw) is family_contracts.DiagnosticRawNumbers
        assert component.numeric_kind is family_contracts.DiagnosticNumericKind.FINITE_NUMBER
        with pytest.raises(DiagnosticError) as arity:
            family_contracts.DiagnosticRawNumbers.create(metric.field, ())
        assert str(arity.value) == "diagnostic result arity disagrees with its component registry"
        with pytest.raises(DiagnosticError, match="lowercase SHA-256"):
            family_contracts.require_sha256("invalid", "snapshot")

    def should_refuse_values_outside_the_admitted_closed_registry(self) -> None:
        # Given: strings have the right spelling but are not closed registry identities.
        # When: malformed private DTOs are constructed, without any native custody authority.
        with pytest.raises(DiagnosticError) as component:
            family_contracts.DiagnosticComponentDefinition(
                "value",
                "finite_number",  # type: ignore[arg-type] # negative control: spelling is not an enum member.
            )
        with pytest.raises(DiagnosticError) as field:
            family_contracts.DiagnosticFieldDefinition(
                "diagnostics.raw.v1.value",
                "per_layer",  # type: ignore[arg-type] # negative control: spelling is not an enum member.
                "diagnostics.formula.v1.value",
                family_contracts.DiagnosticProvenanceClass.ENGINE_SNAPSHOT,
                (
                    family_contracts.DiagnosticComponentDefinition(
                        "value", family_contracts.DiagnosticNumericKind.FINITE_NUMBER
                    ),
                ),
            )
        # Then: common malformed-DTO wording is explicit; valid storage/inspection is unaffected.
        assert str(component.value) == "diagnostic component kind is outside the registry"
        assert str(field.value) == "diagnostic field is outside the closed raw-v1 registry"
