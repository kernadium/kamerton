//! Exact inspect output projection of existing typed diagnostic results; no metric is recomputed.
use super::{
    operation_failure::OperationFailure,
    snapshot_json::{array, content, object, string},
};
use kamerton_contracts::v1::{ArtifactReference, ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_diagnostics::{
    DiagnosticEvidenceDisposition, DiagnosticInspection, DiagnosticMetric,
    DiagnosticProvenanceClass, DiagnosticRawValue,
};

pub(super) fn project(
    inspection: &DiagnosticInspection,
    generation: &str,
    inputs: &[ArtifactReference],
    block_count: u64,
) -> Result<Vec<u8>, OperationFailure> {
    let mut sorted_inputs = inputs.iter().collect::<Vec<_>>();
    sorted_inputs.sort_by_key(|input| input.name());
    let identities = array(sorted_inputs.into_iter().map(content));
    let metrics = inspection
        .metrics()
        .iter()
        .map(|metric| metric_json(metric, inputs, block_count))
        .collect::<Result<Vec<_>, _>>()?;
    canonicalize_protocol_json(&object(vec![
        (
            "registry_contract_id",
            string(inspection.registry_version()),
        ),
        (
            "configuration_sha256",
            string(inspection.configuration_sha256()),
        ),
        ("parameter_generation_id", string(generation)),
        (
            "snapshot_identity_sha256",
            string(inspection.snapshot_identity_sha256()),
        ),
        (
            "inspection_identity_sha256",
            string(inspection.inspection_identity_sha256()),
        ),
        ("evidence_artifact_identities", identities),
        ("metrics", array(metrics)),
    ]))
    .map_err(OperationFailure::failed)
}

fn metric_json(
    metric: &DiagnosticMetric,
    inputs: &[ArtifactReference],
    block_count: u64,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let (disposition, values, provenance, unavailable) = match metric.disposition() {
        DiagnosticEvidenceDisposition::Observed => {
            let identities = super::inspection_evidence::project(metric, block_count, inputs)?;
            let (values, provenance) = observed(metric, &identities)?;
            ("Observed", values, provenance, ProtocolJsonValue::Null)
        }
        DiagnosticEvidenceDisposition::NoEvidence => {
            let reason = metric
                .unavailable_reason()
                .ok_or_else(|| OperationFailure::failed("no-evidence diagnostic reason absent"))?;
            (
                "NoEvidence",
                ProtocolJsonValue::Null,
                ProtocolJsonValue::Null,
                object(vec![
                    ("reason_id", string(reason.reason_code())),
                    ("message", string(reason.message())),
                ]),
            )
        }
    };
    Ok(object(vec![
        (
            "subject_id",
            string(metric.subject_id().canonical_identity()),
        ),
        ("field_id", string(metric.field().field_id())),
        ("formula_id", string(metric.field().formula_id())),
        ("disposition", string(disposition)),
        ("values", values),
        ("provenance", provenance),
        ("unavailable_reason", unavailable),
        (
            "evaluation_identity_sha256",
            string(metric.evaluation_identity_sha256()),
        ),
    ]))
}

fn observed(
    metric: &DiagnosticMetric,
    identities: &ProtocolJsonValue,
) -> Result<(ProtocolJsonValue, ProtocolJsonValue), OperationFailure> {
    let values = metric
        .raw_numbers()
        .ok_or_else(|| OperationFailure::failed("observed diagnostic numbers absent"))?;
    let components = metric.field().components();
    if components.len() != values.values().len() || components.is_empty() {
        return Err(OperationFailure::failed(
            "observed diagnostic components differ",
        ));
    }
    let values = components
        .iter()
        .zip(values.values())
        .map(|(component, value)| {
            let (kind, value) = match value {
                DiagnosticRawValue::FiniteNumber(value) => ("finite_number", finite(*value)?),
                DiagnosticRawValue::UnsignedCount(value) => {
                    ("unsigned_count", string(value.to_string()))
                }
            };
            Ok(object(vec![
                ("component_id", string(component.identity())),
                ("numeric_kind", string(kind)),
                ("value", value),
            ]))
        })
        .collect::<Result<Vec<_>, OperationFailure>>()?;
    let provenance = metric
        .provenance()
        .ok_or_else(|| OperationFailure::failed("observed diagnostic provenance absent"))?;
    let class = match provenance.provenance_class() {
        DiagnosticProvenanceClass::EngineSnapshot => "EngineSnapshot",
        DiagnosticProvenanceClass::OptimizerSnapshot => "OptimizerSnapshot",
        DiagnosticProvenanceClass::EngineAndOptimizerSnapshots => "EngineAndOptimizerSnapshots",
    };
    Ok((
        array(values),
        object(vec![
            ("provenance_class", string(class)),
            ("identity_sha256", string(provenance.identity_sha256())),
            ("evidence_artifact_identities", identities.clone()),
        ]),
    ))
}

fn finite(value: f64) -> Result<ProtocolJsonValue, OperationFailure> {
    if !value.is_finite() {
        return Err(OperationFailure::classified(
            super::operation_failure::OperationFailureClass::NonFinite,
            "diagnostic result number is not finite",
        ));
    }
    Ok(ProtocolJsonValue::Number(format!("{value:e}").into()))
}
