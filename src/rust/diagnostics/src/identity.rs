//! Exact SHA-256 identities for snapshots, evaluations, and inspections.

use kamerton_cryptography::Sha256;

use super::{
    DiagnosticEvidenceDisposition, DiagnosticFieldDefinition, DiagnosticMetric,
    DiagnosticProvenance, DiagnosticRawNumbers, DiagnosticRawValue, DiagnosticSubjectId,
    DiagnosticUnavailableReason,
};

pub(crate) fn snapshot_identity(
    configuration_sha256: &str,
    engine_identity_sha256: &str,
    optimizer_identity_sha256: Option<&str>,
) -> String {
    let mut digest = Sha256::new();
    append_text(&mut digest, "kamerton.diagnostic-snapshot/v1");
    append_text(&mut digest, configuration_sha256);
    append_text(&mut digest, engine_identity_sha256);
    append_text(
        &mut digest,
        optimizer_identity_sha256.unwrap_or("no_optimizer_snapshot"),
    );
    digest.finalize_hex()
}

pub(crate) struct EvaluationIdentityInput<'evidence> {
    pub(crate) configuration_sha256: &'evidence str,
    pub(crate) snapshot_identity_sha256: &'evidence str,
    pub(crate) subject_id: &'evidence DiagnosticSubjectId,
    pub(crate) field: &'evidence DiagnosticFieldDefinition,
    pub(crate) disposition: DiagnosticEvidenceDisposition,
    pub(crate) raw_numbers: Option<&'evidence DiagnosticRawNumbers>,
    pub(crate) provenance: Option<&'evidence DiagnosticProvenance>,
    pub(crate) unavailable_reason: Option<&'evidence DiagnosticUnavailableReason>,
}

pub(crate) fn evaluation_identity(input: &EvaluationIdentityInput<'_>) -> String {
    let mut digest = Sha256::new();
    append_text(&mut digest, "kamerton.diagnostic-formula-evaluation/v1");
    append_text(&mut digest, input.configuration_sha256);
    append_text(&mut digest, input.snapshot_identity_sha256);
    append_text(&mut digest, input.subject_id.canonical_identity());
    append_text(&mut digest, input.field.field_id());
    append_text(&mut digest, input.field.formula_id());
    append_text(&mut digest, input.disposition.identifier());
    append_text(
        &mut digest,
        input
            .provenance
            .map_or("no_evidence", DiagnosticProvenance::identity_sha256),
    );
    append_text(
        &mut digest,
        input
            .unavailable_reason
            .map_or("evidence_available", |reason| reason.reason_code()),
    );
    append_text(
        &mut digest,
        input
            .unavailable_reason
            .map_or("evidence_available", |reason| reason.message()),
    );
    for (component_index, component) in input.field.components().iter().enumerate() {
        append_text(&mut digest, component.identity());
        append_text(&mut digest, component.numeric_kind().identifier());
        if let Some(numbers) = input.raw_numbers {
            append_raw_value(&mut digest, numbers.values()[component_index]);
        }
    }
    digest.finalize_hex()
}

pub(crate) fn inspection_identity(
    registry_version: &str,
    configuration_sha256: &str,
    snapshot_identity_sha256: &str,
    metrics: &[DiagnosticMetric],
) -> String {
    let mut digest = Sha256::new();
    append_text(&mut digest, "kamerton.diagnostic-inspection/v1");
    append_text(&mut digest, registry_version);
    append_text(&mut digest, configuration_sha256);
    append_text(&mut digest, snapshot_identity_sha256);
    for metric in metrics {
        append_text(&mut digest, metric.subject_id.canonical_identity());
        append_text(&mut digest, metric.field.field_id());
        append_text(&mut digest, &metric.evaluation_identity_sha256);
    }
    digest.finalize_hex()
}

fn append_raw_value(digest: &mut Sha256, value: DiagnosticRawValue) {
    let bits = match value {
        DiagnosticRawValue::FiniteNumber(number) => number.to_bits(),
        DiagnosticRawValue::UnsignedCount(count) => count,
    };
    digest.update(&bits.to_le_bytes());
}

fn append_text(digest: &mut Sha256, value: &str) {
    digest.update(value.as_bytes());
    digest.update(&[0]);
}
