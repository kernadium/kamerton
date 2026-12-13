//! Complete authenticated read-only diagnostic inspection operation.

use kamerton_cryptography::is_lowercase_sha256_hex;

use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan};

use super::evaluation::{self, FormulaRequest};
use super::{
    DIAGNOSTIC_FIELD_CONTRACT_ID, DiagnosticError, DiagnosticEvidenceDisposition,
    DiagnosticFieldDefinition, DiagnosticProvenance, DiagnosticRawNumbers, DiagnosticSubjectId,
    DiagnosticUnavailableReason, ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot, identity, registry,
};

/// Borrowed inputs for one read-only inspection operation.
pub struct DiagnosticInspectionRequest<'snapshot> {
    configuration: &'snapshot AdmittedConfiguration,
    engine_snapshot: &'snapshot dyn ReadOnlyDiagnosticEngineSnapshot,
    optimizer_snapshot: Option<&'snapshot dyn ReadOnlyDiagnosticOptimizerSnapshot>,
}

impl<'snapshot> DiagnosticInspectionRequest<'snapshot> {
    /// Binds an admitted configuration to immutable engine and optional optimizer snapshots.
    #[must_use]
    pub const fn new(
        configuration: &'snapshot AdmittedConfiguration,
        engine_snapshot: &'snapshot dyn ReadOnlyDiagnosticEngineSnapshot,
        optimizer_snapshot: Option<&'snapshot dyn ReadOnlyDiagnosticOptimizerSnapshot>,
    ) -> Self {
        Self {
            configuration,
            engine_snapshot,
            optimizer_snapshot,
        }
    }
}

/// One complete typed result cell in a diagnostic inspection.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagnosticMetric {
    pub(crate) subject_id: DiagnosticSubjectId,
    pub(crate) field: DiagnosticFieldDefinition,
    pub(crate) disposition: DiagnosticEvidenceDisposition,
    pub(crate) raw_numbers: Option<DiagnosticRawNumbers>,
    pub(crate) provenance: Option<DiagnosticProvenance>,
    pub(crate) unavailable_reason: Option<DiagnosticUnavailableReason>,
    pub(crate) evaluation_identity_sha256: String,
}

impl DiagnosticMetric {
    /// Returns the configuration-derived subject.
    #[must_use]
    pub const fn subject_id(&self) -> &DiagnosticSubjectId {
        &self.subject_id
    }

    /// Returns the closed field definition.
    #[must_use]
    pub const fn field(&self) -> &DiagnosticFieldDefinition {
        &self.field
    }

    /// Returns the evidence disposition.
    #[must_use]
    pub const fn disposition(&self) -> DiagnosticEvidenceDisposition {
        self.disposition
    }

    /// Returns raw values only for an observed metric.
    #[must_use]
    pub const fn raw_numbers(&self) -> Option<&DiagnosticRawNumbers> {
        self.raw_numbers.as_ref()
    }

    /// Returns authenticated provenance only for an observed metric.
    #[must_use]
    pub const fn provenance(&self) -> Option<&DiagnosticProvenance> {
        self.provenance.as_ref()
    }

    /// Returns a structured reason only for a no-evidence metric.
    #[must_use]
    pub const fn unavailable_reason(&self) -> Option<&DiagnosticUnavailableReason> {
        self.unavailable_reason.as_ref()
    }

    /// Returns the complete formula-evaluation identity.
    #[must_use]
    pub fn evaluation_identity_sha256(&self) -> &str {
        &self.evaluation_identity_sha256
    }
}

/// One complete immutable raw diagnostic inspection.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagnosticInspection {
    registry_version: &'static str,
    configuration_sha256: String,
    snapshot_identity_sha256: String,
    metrics: Box<[DiagnosticMetric]>,
    inspection_identity_sha256: String,
}

impl DiagnosticInspection {
    /// Returns the frozen raw-field registry identity.
    #[must_use]
    pub const fn registry_version(&self) -> &'static str {
        self.registry_version
    }

    /// Returns the admitted configuration identity.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the combined engine and optional optimizer snapshot identity.
    #[must_use]
    pub fn snapshot_identity_sha256(&self) -> &str {
        &self.snapshot_identity_sha256
    }

    /// Returns every required subject and field cell in frozen order.
    #[must_use]
    pub fn metrics(&self) -> &[DiagnosticMetric] {
        &self.metrics
    }

    /// Returns the complete inspection identity.
    #[must_use]
    pub fn inspection_identity_sha256(&self) -> &str {
        &self.inspection_identity_sha256
    }
}

pub(super) fn inspect(
    request: DiagnosticInspectionRequest<'_>,
) -> Result<DiagnosticInspection, DiagnosticError> {
    authenticate_snapshots(&request)?;
    let snapshot_identity_sha256 = identity::snapshot_identity(
        request.configuration.configuration_sha256(),
        request.engine_snapshot.snapshot_identity_sha256(),
        request
            .optimizer_snapshot
            .map(ReadOnlyDiagnosticOptimizerSnapshot::snapshot_identity_sha256),
    );
    let parameter_plan = ParameterShapePlan::new(request.configuration.model_configuration());
    let subjects =
        registry::subjects(request.configuration.model_configuration(), &parameter_plan)?;
    let mut metrics = Vec::new();
    let mut metric_count = 0_usize;
    for subject_id in &subjects {
        let field_count = registry::diagnostic_fields()
            .iter()
            .filter(|field| field.level() == subject_id.level())
            .count();
        metric_count = metric_count
            .checked_add(field_count)
            .ok_or(DiagnosticError::SubjectRosterOverflow)?;
    }
    metrics
        .try_reserve_exact(metric_count)
        .map_err(|_| DiagnosticError::AllocationFailed)?;
    for subject_id in &subjects {
        for field in registry::diagnostic_fields()
            .iter()
            .filter(|field| field.level() == subject_id.level())
        {
            metrics.push(evaluation::evaluate(&FormulaRequest {
                configuration: request.configuration,
                parameter_plan: &parameter_plan,
                snapshot_identity_sha256: &snapshot_identity_sha256,
                engine_snapshot: request.engine_snapshot,
                optimizer_snapshot: request.optimizer_snapshot,
                subject_id,
                field,
            })?);
        }
    }
    let metrics = metrics.into_boxed_slice();
    let inspection_identity_sha256 = identity::inspection_identity(
        DIAGNOSTIC_FIELD_CONTRACT_ID,
        request.configuration.configuration_sha256(),
        &snapshot_identity_sha256,
        &metrics,
    );
    Ok(DiagnosticInspection {
        registry_version: DIAGNOSTIC_FIELD_CONTRACT_ID,
        configuration_sha256: request.configuration.configuration_sha256().to_owned(),
        snapshot_identity_sha256,
        metrics,
        inspection_identity_sha256,
    })
}

fn authenticate_snapshots(
    request: &DiagnosticInspectionRequest<'_>,
) -> Result<(), DiagnosticError> {
    require_identity(
        request.engine_snapshot.snapshot_identity_sha256(),
        "engine snapshot",
    )?;
    let configuration_sha256 = request.configuration.configuration_sha256();
    if request.engine_snapshot.configuration_sha256() != configuration_sha256 {
        return Err(DiagnosticError::EngineConfigurationMismatch);
    }
    let Some(optimizer_snapshot) = request.optimizer_snapshot else {
        return Ok(());
    };
    let optimizer_configuration = request
        .configuration
        .optimizer_configuration()
        .ok_or(DiagnosticError::OptimizerEvidenceRequiresTraining)?;
    require_identity(
        optimizer_snapshot.snapshot_identity_sha256(),
        "optimizer snapshot",
    )?;
    if optimizer_snapshot.configuration_sha256() != configuration_sha256
        || optimizer_snapshot.parameter_generation_id()
            != request.engine_snapshot.parameter_generation_id()
        || optimizer_snapshot.optimizer_variant_id()
            != optimizer_configuration.optimizer_variant().identifier()
    {
        return Err(DiagnosticError::SnapshotBindingMismatch);
    }
    Ok(())
}

fn require_identity(value: &str, role: &'static str) -> Result<(), DiagnosticError> {
    if !is_lowercase_sha256_hex(value) {
        return Err(DiagnosticError::InvalidIdentity(role));
    }
    Ok(())
}
