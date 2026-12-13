//! Known-answer tests for the frozen deterministic diagnostic reductions.

use std::error::Error;

use super::diagnostic_test_support::{CompleteEngineSnapshot, CompleteOptimizerSnapshot};
use super::{
    DiagnosticEvidenceDisposition, DiagnosticInspectionRequest, DiagnosticMetric,
    DiagnosticProvenanceClass, DiagnosticRawValue, DiagnosticUnavailableReasonCode, inspect,
};

#[test]
fn should_match_independent_fixed_bits_when_every_formula_family_is_inspected()
-> Result<(), Box<dyn Error>> {
    // Given: hand-authored batch-three signals, sparse parameters, gradients, and moments.
    let configuration = super::diagnostic_test_support::configuration()?;
    let engine_snapshot = CompleteEngineSnapshot::new(&configuration)?;
    let optimizer_snapshot = CompleteOptimizerSnapshot::new(&configuration)?;

    // When: the complete frozen raw-field registry inspects the immutable snapshots.
    let inspection = inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &engine_snapshot,
        Some(&optimizer_snapshot),
    ))?;

    // Then: every formula family retains the independent binary64 known answers and provenance.
    assert_eq!(inspection.metrics().len(), 63);
    assert_number_bits(
        metric(&inspection, "per_neuron:0:0", "activation_statistics")?,
        &[
            0x3ff5_5555_5555_5555,
            0x3ff3_f49c_0b9a_d4dc,
            0,
            0x4008_0000_0000_0000,
        ],
    );
    assert_number_bits(
        metric(&inspection, "per_neuron:0:0", "gradient_statistics")?,
        &[
            0x3fd5_5555_5555_5555,
            0x3ffb_31dc_7ec2_ea9e,
            0x4008_0000_0000_0000,
        ],
    );
    assert_number_bits(
        metric(&inspection, "per_neuron:0:0", "contribution_score")?,
        &[0x401a_aaaa_aaaa_aaaa],
    );
    assert_number_bits(
        metric(&inspection, "per_neuron:0:0", "error_correlation_score")?,
        &[0x3fe9_2492_4924_924a],
    );
    assert_number_bits(
        metric(&inspection, "per_neuron:0:0", "gate_open_rate")?,
        &[0x3ff0_0000_0000_0000, 0x3fef_ffa0_cb34_6f89],
    );
    assert_number_bits(
        metric(&inspection, "per_weight_block:0:0", "absolute_mean")?,
        &[0x3ffc_0000_0000_0000, 0x3ff0_0000_0000_0000],
    );
    assert_number_bits(
        metric(&inspection, "per_weight_block:0:0", "moment_norms")?,
        &[0x4008_0000_0000_0000, 0x4010_0000_0000_0000],
    );
    assert_number_bits(
        metric(&inspection, "per_layer:0", "activation_norm")?,
        &[0x4000_5476_6607_9ba7],
    );
    assert_number_bits(
        metric(&inspection, "per_layer:0", "weight_norm")?,
        &[0x401c_48c6_001f_0ac0],
    );
    assert_count(metric(&inspection, "per_layer:0", "dead_neuron_count")?, 1);
    assert_count(metric(&inspection, "per_layer:0", "saturation_count")?, 2);
    let update = metric(
        &inspection,
        "per_weight_block:0:0",
        "update_to_weight_ratio",
    )?;
    assert_eq!(
        update.provenance().map(|value| value.provenance_class()),
        Some(DiagnosticProvenanceClass::EngineAndOptimizerSnapshots)
    );
    assert_eq!(
        update.provenance().map(|value| value.identity_sha256()),
        Some(inspection.snapshot_identity_sha256())
    );
    Ok(())
}

#[test]
fn should_exclude_exact_boundaries_when_strict_threshold_fractions_are_reduced()
-> Result<(), Box<dyn Error>> {
    // Given: values below, exactly at, and above both frozen absolute thresholds.
    let values = super::DiagnosticNumericSeries::new(&[0.0, 5.0e-9, 1.0e-8, 5.0e-5, 1.0e-4])?;

    // When: manual sequential strict reductions evaluate both thresholds.
    let zero =
        super::reductions::strict_absolute_fraction(&values, super::reductions::ZERO_ABSOLUTE)?;
    let near_zero = super::reductions::strict_absolute_fraction(
        &values,
        super::reductions::NEAR_ZERO_ABSOLUTE,
    )?;

    // Then: equality remains excluded and the independent known bits are unchanged.
    assert_eq!(zero.to_bits(), 0x3fd9_9999_9999_999a);
    assert_eq!(near_zero.to_bits(), 0x3fe9_9999_9999_999a);
    Ok(())
}

#[test]
fn should_emit_structured_no_evidence_when_read_only_sources_are_absent()
-> Result<(), Box<dyn Error>> {
    // Given: an authenticated identity-only engine snapshot with no retained numeric evidence.
    let configuration = super::diagnostic_test_support::configuration()?;
    let engine_snapshot = IdentityOnlyEngineSnapshot {
        configuration_sha256: configuration.configuration_sha256(),
    };

    // When: inspection evaluates every required cell without an optimizer snapshot.
    let inspection = inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &engine_snapshot,
        None,
    ))?;

    // Then: required cells remain present with closed reasons rather than null or omission.
    assert_eq!(inspection.metrics().len(), 63);
    let activation = metric(&inspection, "per_neuron:0:0", "activation_statistics")?;
    assert_eq!(
        activation.disposition(),
        DiagnosticEvidenceDisposition::NoEvidence
    );
    assert_eq!(
        activation.unavailable_reason().map(|reason| reason.value()),
        Some(DiagnosticUnavailableReasonCode::ActivationSourceUnavailable)
    );
    let update = metric(
        &inspection,
        "per_weight_block:0:0",
        "update_to_weight_ratio",
    )?;
    assert_eq!(
        update.unavailable_reason().map(|reason| reason.value()),
        Some(DiagnosticUnavailableReasonCode::ParameterSourceUnavailable)
    );
    assert_count(metric(&inspection, "per_layer:1", "dead_neuron_count")?, 0);
    Ok(())
}

struct IdentityOnlyEngineSnapshot<'configuration> {
    configuration_sha256: &'configuration str,
}

impl super::ReadOnlyDiagnosticEngineSnapshot for IdentityOnlyEngineSnapshot<'_> {
    fn configuration_sha256(&self) -> &str {
        self.configuration_sha256
    }

    fn parameter_generation_id(&self) -> &str {
        super::diagnostic_test_support::GENERATION_IDENTITY
    }

    fn snapshot_identity_sha256(&self) -> &str {
        super::diagnostic_test_support::ENGINE_IDENTITY
    }

    fn parameter_gradient(&self, _: usize) -> Option<&super::DiagnosticNumericSeries> {
        None
    }

    fn per_sample_losses(&self) -> Option<&super::DiagnosticNumericSeries> {
        None
    }

    fn layer_signal(
        &self,
        _: usize,
        _: super::DiagnosticLayerSignal,
    ) -> Option<&super::DiagnosticNumericMatrix> {
        None
    }

    fn neuron_signal(
        &self,
        _: usize,
        _: super::DiagnosticNeuronSignal,
    ) -> Option<&super::DiagnosticNumericMatrix> {
        None
    }

    fn parameter(&self, _: usize) -> Option<&super::DiagnosticNumericSeries> {
        None
    }
}

fn metric<'inspection>(
    inspection: &'inspection super::DiagnosticInspection,
    subject_identity: &str,
    field_suffix: &str,
) -> Result<&'inspection DiagnosticMetric, Box<dyn Error>> {
    inspection
        .metrics()
        .iter()
        .find(|metric| {
            metric.subject_id().canonical_identity() == subject_identity
                && metric
                    .field()
                    .field_id()
                    .ends_with(&format!(".{field_suffix}"))
        })
        .ok_or_else(|| "required diagnostic metric is absent".into())
}

fn assert_number_bits(metric: &DiagnosticMetric, expected: &[u64]) {
    assert_eq!(
        metric.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    let observed = metric.raw_numbers().map(|numbers| {
        numbers
            .values()
            .iter()
            .map(|value| match value {
                DiagnosticRawValue::FiniteNumber(number) => number.to_bits(),
                DiagnosticRawValue::UnsignedCount(_) => u64::MAX,
            })
            .collect::<Vec<_>>()
    });
    assert_eq!(observed, Some(expected.to_vec()));
}

fn assert_count(metric: &DiagnosticMetric, expected: u64) {
    assert_eq!(
        metric.disposition(),
        DiagnosticEvidenceDisposition::Observed
    );
    assert_eq!(
        metric.raw_numbers().map(|numbers| numbers.values()),
        Some([DiagnosticRawValue::UnsignedCount(expected)].as_slice())
    );
}
