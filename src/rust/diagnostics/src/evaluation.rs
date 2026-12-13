//! Formula dispatch and authenticated evidence-variant construction.

use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan};

use super::{
    DiagnosticError, DiagnosticEvidenceDisposition, DiagnosticFieldDefinition, DiagnosticLevel,
    DiagnosticMetric, DiagnosticProvenance, DiagnosticProvenanceClass, DiagnosticRawNumbers,
    DiagnosticSubjectId, DiagnosticUnavailableReason, DiagnosticUnavailableReasonCode,
    ReadOnlyDiagnosticEngineSnapshot, ReadOnlyDiagnosticOptimizerSnapshot, identity,
};

pub(crate) struct FormulaRequest<'snapshot> {
    pub(crate) configuration: &'snapshot AdmittedConfiguration,
    pub(crate) parameter_plan: &'snapshot ParameterShapePlan,
    pub(crate) snapshot_identity_sha256: &'snapshot str,
    pub(crate) engine_snapshot: &'snapshot dyn ReadOnlyDiagnosticEngineSnapshot,
    pub(crate) optimizer_snapshot: Option<&'snapshot dyn ReadOnlyDiagnosticOptimizerSnapshot>,
    pub(crate) subject_id: &'snapshot DiagnosticSubjectId,
    pub(crate) field: &'snapshot DiagnosticFieldDefinition,
}

impl FormulaRequest<'_> {
    pub(crate) fn batch_size(&self) -> Result<usize, DiagnosticError> {
        self.configuration
            .workload_configuration()
            .map(|workload| workload.batch_size() as usize)
            .ok_or(DiagnosticError::SnapshotShapeMismatch(
                "workload is absent for batch evidence",
            ))
    }
}

pub(crate) fn evaluate(request: &FormulaRequest<'_>) -> Result<DiagnosticMetric, DiagnosticError> {
    match request.subject_id.level() {
        DiagnosticLevel::PerNeuron => super::neuron_formulas::evaluate(request),
        DiagnosticLevel::PerWeightBlock => super::weight_block_formulas::evaluate(request),
        DiagnosticLevel::PerLayer => super::layer_formulas::evaluate(request),
    }
}

pub(crate) fn observe_engine(
    request: &FormulaRequest<'_>,
    raw_numbers: DiagnosticRawNumbers,
) -> Result<DiagnosticMetric, DiagnosticError> {
    observed(
        request,
        raw_numbers,
        DiagnosticProvenanceClass::EngineSnapshot,
        request.engine_snapshot.snapshot_identity_sha256(),
    )
}

pub(crate) fn observe_optimizer(
    request: &FormulaRequest<'_>,
    raw_numbers: DiagnosticRawNumbers,
) -> Result<DiagnosticMetric, DiagnosticError> {
    let optimizer = request
        .optimizer_snapshot
        .ok_or(DiagnosticError::InternalContract(
            "optimizer evidence absent",
        ))?;
    observed(
        request,
        raw_numbers,
        DiagnosticProvenanceClass::OptimizerSnapshot,
        optimizer.snapshot_identity_sha256(),
    )
}

pub(crate) fn observe_combined(
    request: &FormulaRequest<'_>,
    raw_numbers: DiagnosticRawNumbers,
) -> Result<DiagnosticMetric, DiagnosticError> {
    request
        .optimizer_snapshot
        .ok_or(DiagnosticError::InternalContract(
            "optimizer evidence absent",
        ))?;
    observed(
        request,
        raw_numbers,
        DiagnosticProvenanceClass::EngineAndOptimizerSnapshots,
        request.snapshot_identity_sha256,
    )
}

pub(crate) fn no_evidence(
    request: &FormulaRequest<'_>,
    reason_code: DiagnosticUnavailableReasonCode,
) -> Result<DiagnosticMetric, DiagnosticError> {
    let reason = DiagnosticUnavailableReason::from(reason_code);
    let disposition = DiagnosticEvidenceDisposition::NoEvidence;
    let evaluation_identity_sha256 =
        identity::evaluation_identity(&identity::EvaluationIdentityInput {
            configuration_sha256: request.configuration.configuration_sha256(),
            snapshot_identity_sha256: request.snapshot_identity_sha256,
            subject_id: request.subject_id,
            field: request.field,
            disposition,
            raw_numbers: None,
            provenance: None,
            unavailable_reason: Some(&reason),
        });
    Ok(DiagnosticMetric {
        subject_id: request.subject_id.clone(),
        field: *request.field,
        disposition,
        raw_numbers: None,
        provenance: None,
        unavailable_reason: Some(reason),
        evaluation_identity_sha256,
    })
}

fn observed(
    request: &FormulaRequest<'_>,
    raw_numbers: DiagnosticRawNumbers,
    provenance_class: DiagnosticProvenanceClass,
    provenance_identity: &str,
) -> Result<DiagnosticMetric, DiagnosticError> {
    if provenance_class != request.field.provenance_class() {
        return Err(DiagnosticError::InternalContract(
            "formula provenance class",
        ));
    }
    let provenance = DiagnosticProvenance::new(provenance_class, provenance_identity)?;
    let disposition = DiagnosticEvidenceDisposition::Observed;
    let evaluation_identity_sha256 =
        identity::evaluation_identity(&identity::EvaluationIdentityInput {
            configuration_sha256: request.configuration.configuration_sha256(),
            snapshot_identity_sha256: request.snapshot_identity_sha256,
            subject_id: request.subject_id,
            field: request.field,
            disposition,
            raw_numbers: Some(&raw_numbers),
            provenance: Some(&provenance),
            unavailable_reason: None,
        });
    Ok(DiagnosticMetric {
        subject_id: request.subject_id.clone(),
        field: *request.field,
        disposition,
        raw_numbers: Some(raw_numbers),
        provenance: Some(provenance),
        unavailable_reason: None,
        evaluation_identity_sha256,
    })
}
