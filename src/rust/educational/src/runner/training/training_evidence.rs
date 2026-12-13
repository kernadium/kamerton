//! Closed mandatory gradient snapshot and before/after update evidence for one train-step.

use super::super::operation_error::OperationFailure;
use super::super::publication::verb_publication::ReportProvenance;
use super::training_step::{StateIdentity, TrainingStep};
use crate::configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, ProtocolJsonValue};

pub(in crate::runner) fn provenance(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    step: &TrainingStep,
    outputs: &[ArtifactReference],
    producer: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let snapshot = super::super::snapshot::gradient_snapshot::project(
        request,
        configuration,
        super::super::snapshot::gradient_snapshot::GradientSnapshotBinding {
            generation: &step.before.generation,
            fingerprint: &step.before.fingerprint,
            payload: &step.gradient_snapshot,
            artifact: find(outputs, "gradient_snapshot")?,
        },
        producer,
    )?;
    let update = update(request, &step.before, &step.after, outputs)?;
    let provenance = ReportProvenance {
        snapshots: vec![snapshot],
        update_evidence: Some(update),
        source_state_configuration_sha256: Some(&step.source_configuration_sha256),
        ..ReportProvenance::default()
    };
    Ok(provenance.into_json())
}

pub(in crate::runner) fn update(
    request: &EngineRequest,
    before: &StateIdentity,
    after: &StateIdentity,
    outputs: &[ArtifactReference],
) -> Result<ProtocolJsonValue, OperationFailure> {
    use kamerton_host_runner::update_evidence::{self, StateSide};
    update_evidence::update(
        request,
        StateSide {
            generation: &before.generation,
            update_count: before.update_count,
        },
        StateSide {
            generation: &after.generation,
            update_count: after.update_count,
        },
        outputs,
        find,
    )
}

fn find<'artifact>(
    artifacts: &'artifact [ArtifactReference],
    name: &str,
) -> Result<&'artifact ArtifactReference, OperationFailure> {
    artifacts
        .iter()
        .find(|artifact| artifact.name() == name)
        .ok_or_else(|| OperationFailure::failed("complete state/snapshot output binding absent"))
}
