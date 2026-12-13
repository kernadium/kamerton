//! Authenticated apply-optimizer inputs and every join made before numerical work.
//!
//! The gradient snapshot is bound to its backward producer report, whose complete configuration
//! must equal this request's and whose consumed parameters must be this request's parameters.
//! The freeze selection is the request-local leaf, and the initialization record is admitted
//! against the model; the ledger join and state loading follow in the composition.

use kamerton_configuration::{AdmittedConfiguration, ConfigurationError, InitializationRecord};
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, FreezeLeafDecodeError, ProtocolJsonValue,
    canonicalize_protocol_json, decode_freeze_ordinals,
};

use super::artifact_authentication::AuthenticatedInputs;
use super::last_reset_event;
use super::operation_failure::OperationFailure;
use super::optimizer_transaction::SourceState;
use super::producer_bindings::{
    ContentIdentity, GradientSnapshotEvidence, gradient_snapshot_evidence,
};
use super::producer_report::{ProducerReport, ProducerReportError};
use super::{snapshot_inventory, snapshot_json};

/// One authenticated input: its exact bytes and its declared reference.
#[derive(Clone, Copy)]
pub(super) struct Input<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) reference: &'a ArtifactReference,
}

impl<'a> Input<'a> {
    /// Returns the bytes with their declared extent and digest.
    pub(super) fn artifact(self) -> (&'a [u8], u64, &'a str) {
        (self.bytes, self.bytes.len() as u64, self.reference.sha256())
    }
}

/// The six authenticated training-state inputs shared by optimizer update and training verbs.
pub(super) struct TrainingStateInputs<'a> {
    pub(super) parameters: Input<'a>,
    pub(super) state: SourceState<'a>,
    pub(super) freeze: Input<'a>,
    pub(super) initialization: InitializationRecord,
    pub(super) frozen_ordinals: Vec<u64>,
}

/// Authenticates and admits the six shared training-state inputs before numerical work.
pub(super) fn admit_training_state<'a>(
    request: &'a EngineRequest,
    authenticated: &'a AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<TrainingStateInputs<'a>, OperationFailure> {
    let input = |role: &str| authenticated_input(request, authenticated, role);
    let record = input("initialization_record")?;
    let freeze = input("freeze_selection")?;
    let parameters = input("parameters")?;
    let state = SourceState {
        descriptor: input("optimizer_state")?,
        tensorpack: input("optimizer_state_tensorpack")?,
        ledger: input("neuron_reset_ledger")?,
    };
    let initialization = admit_record(record, configuration)?;
    let frozen_ordinals = freeze_ordinals(freeze.bytes).map_err(OperationFailure::usage)?;
    Ok(TrainingStateInputs {
        parameters,
        state,
        freeze,
        initialization,
        frozen_ordinals,
    })
}

/// Every apply-optimizer input after authentication and the report joins.
pub(super) struct ApplyInputs<'a> {
    pub(super) parameters: Input<'a>,
    pub(super) snapshot: Input<'a>,
    pub(super) state: SourceState<'a>,
    pub(super) freeze: Input<'a>,
    pub(super) initialization: InitializationRecord,
    pub(super) frozen_ordinals: Vec<u64>,
    pub(super) evidence: GradientSnapshotEvidence,
    /// The authenticated `last_reset_event` bytes, when supplied.
    pub(super) last_reset_event: Option<&'a [u8]>,
}

/// Authenticates the producer report, the freeze leaf and the record, and makes the joins.
pub(super) fn admit<'a>(
    request: &'a EngineRequest,
    authenticated: &'a AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<ApplyInputs<'a>, OperationFailure> {
    let evidence = admit_gradient_evidence(request, authenticated, configuration)?;
    let snapshot = authenticated_input(request, authenticated, "gradient_snapshot")?;
    let training = admit_training_state(request, authenticated, configuration)?;
    let last_reset_event = last_reset_event::supplied(request, authenticated)?;
    Ok(ApplyInputs {
        parameters: training.parameters,
        snapshot,
        state: training.state,
        frozen_ordinals: training.frozen_ordinals,
        freeze: training.freeze,
        initialization: training.initialization,
        evidence,
        last_reset_event,
    })
}

/// The same complete gradient producer join for optimizer application and read-only inspection.
pub(super) fn admit_gradient_evidence(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<GradientSnapshotEvidence, OperationFailure> {
    let input = |role: &str| authenticated_input(request, authenticated, role);
    let report = ProducerReport::decode(input("gradient_snapshot_report")?.bytes)
        .map_err(ProducerReportError::into_failure)?;
    report
        .require_execution(request.requested_execution())
        .map_err(ProducerReportError::into_failure)?;
    let snapshot = input("gradient_snapshot")?;
    let evidence = gradient_snapshot_evidence(&report, snapshot.reference)
        .map_err(ProducerReportError::into_failure)?;
    require_gradient_inventory(&evidence.payload, snapshot.bytes)?;
    if evidence.configuration_sha256.as_ref() != configuration.configuration_sha256() {
        return Err(OperationFailure::usage(
            "gradient snapshot configuration_sha256 differs",
        ));
    }
    require_backward_record(
        request,
        configuration,
        &report,
        &evidence,
        snapshot,
        super::gradient_snapshot::SnapshotKind::Gradient,
    )?;
    let parameters = input("parameters")?;
    if !evidence
        .parameters
        .same_content(&ContentIdentity::of(parameters.reference))
    {
        return Err(OperationFailure::usage(
            "parameters differ from those the gradients were produced from",
        ));
    }
    Ok(evidence)
}

/// Reuses the actual snapshot producer projection to join every closed identity.
pub(super) fn require_backward_record(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    report: &ProducerReport,
    evidence: &GradientSnapshotEvidence,
    snapshot: Input<'_>,
    kind: super::gradient_snapshot::SnapshotKind,
) -> Result<(), OperationFailure> {
    use super::gradient_snapshot::{GradientSnapshotBinding, SnapshotSources};
    use super::snapshot_json::array;
    let record = &evidence.record;
    require_snapshot_execution(record)?;
    require_snapshot_digests(record)?;
    let producer = record
        .object_member("producer_identity")
        .ok_or_else(|| OperationFailure::io("snapshot producer identity absent"))?;
    super::snapshot_producer::validate(producer, request.requested_execution().backend_id())?;
    let original = |identity: &ContentIdentity| {
        ArtifactReference::new(
            identity.name.clone(),
            identity.contract_id.clone(),
            identity.media_type.clone(),
            "lineage-input".into(),
            identity.byte_count.clone(),
            identity.sha256.clone(),
        )
    };
    let input = original(&evidence.input);
    let target = original(&evidence.target);
    for artifact in [&input, &target] {
        if artifact.contract_id() != kamerton_tensorpack::CONTRACT_ID
            || artifact.media_type() != kamerton_tensorpack::MEDIA_TYPE
        {
            return Err(OperationFailure::io(
                "snapshot graph artifact contract differs",
            ));
        }
    }
    require_gradient_sources(report, evidence, kind, request.verb() == "inspect")?;
    let expected = super::gradient_snapshot::project_record(
        request,
        configuration,
        (
            kind,
            GradientSnapshotBinding {
                generation: &evidence.parameter_generation_id,
                fingerprint: &evidence.parameter_fingerprint_sha256,
                payload: snapshot.bytes,
                artifact: snapshot.reference,
            },
            SnapshotSources {
                inputs: array([snapshot_json::content(&input)]),
                target: snapshot_json::content(&target),
            },
        ),
        producer.clone(),
    )?;
    require_projected_record(record, expected, report.verb())
}

/// Validates the representation of every mandatory snapshot digest.
pub(super) fn require_snapshot_digests(record: &ProtocolJsonValue) -> Result<(), OperationFailure> {
    kamerton_contracts::v1::consumed_versions::validate_categories(record)
        .map_err(OperationFailure::io)?;
    for name in [
        "configuration_sha256",
        "parameter_inventory_sha256",
        "parameter_generation_id",
        "parameter_fingerprint_sha256",
    ] {
        kamerton_contracts::v1::require_producer_sha256_member(record, name)
            .map_err(|error| ProducerReportError::from(error).into_failure())?;
    }
    Ok(())
}

/// Uses the ordinary closed execution parser for both nested snapshot identities.
pub(super) fn require_snapshot_execution(
    record: &ProtocolJsonValue,
) -> Result<(), OperationFailure> {
    let value = record
        .object_member("execution_identities")
        .ok_or_else(|| OperationFailure::io("snapshot execution identities absent"))?;
    let names = ["requested_execution", "resolved_execution"];
    if value.object_members().map(<[_]>::len) != Some(names.len()) {
        return Err(OperationFailure::io(
            "snapshot execution identities are not closed",
        ));
    }
    for name in names {
        let execution = value
            .object_member(name)
            .ok_or_else(|| OperationFailure::io("snapshot execution identity absent"))?;
        super::request_schema::parse_execution(execution.clone()).map_err(OperationFailure::io)?;
    }
    Ok(())
}

pub(super) fn require_projected_record(
    record: &ProtocolJsonValue,
    mut expected: ProtocolJsonValue,
    verb: &str,
) -> Result<(), OperationFailure> {
    let ProtocolJsonValue::Object(fields) = &mut expected else {
        return Err(OperationFailure::failed(
            "snapshot projection is not an object",
        ));
    };
    for (name, value) in fields.iter_mut() {
        if name.as_ref() == "snapshot_identity" {
            set_producer_verb(value, verb)?;
        }
    }
    if record.object_members().map(<[_]>::len) != Some(fields.len()) {
        return Err(OperationFailure::io(
            "gradient snapshot is not the closed record",
        ));
    }
    for (name, value) in fields.iter() {
        let supplied = record
            .object_member(name)
            .ok_or_else(|| OperationFailure::io("gradient snapshot member absent"))?;
        if canonicalize_protocol_json(supplied).map_err(OperationFailure::io)?
            != canonicalize_protocol_json(value).map_err(OperationFailure::failed)?
        {
            return Err(OperationFailure::usage(format!(
                "gradient snapshot {name} differs"
            )));
        }
    }
    Ok(())
}

fn set_producer_verb(value: &mut ProtocolJsonValue, verb: &str) -> Result<(), OperationFailure> {
    let ProtocolJsonValue::Object(fields) = value else {
        return Err(OperationFailure::failed("projected snapshot tuple absent"));
    };
    let (_, value) = fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "producer_verb")
        .ok_or_else(|| OperationFailure::failed("projected producer verb absent"))?;
    *value = snapshot_json::string(verb);
    Ok(())
}

fn require_gradient_sources(
    report: &ProducerReport,
    evidence: &GradientSnapshotEvidence,
    kind: super::gradient_snapshot::SnapshotKind,
    inspection: bool,
) -> Result<(), OperationFailure> {
    if evidence.input.name.as_ref() != "input"
        || evidence.target.name.as_ref() != "target"
        || report.input("target").map(ContentIdentity::of).as_ref() != Some(&evidence.target)
        || (report.verb() != "backward-from-cache"
            && report.input("input").map(ContentIdentity::of).as_ref() != Some(&evidence.input))
    {
        return Err(OperationFailure::usage(
            "gradient snapshot graph inputs differ from producer",
        ));
    }
    let Some(ProtocolJsonValue::Array(snapshots)) = report.provenance("snapshots") else {
        return Err(OperationFailure::io("snapshot provenance is not an array"));
    };
    if !inspection
        && matches!(kind, super::gradient_snapshot::SnapshotKind::Gradient)
        && snapshots.len() != 1
    {
        return Err(OperationFailure::usage(
            "ordinary gradient consumption requires exactly one snapshot",
        ));
    }
    if inspection {
        super::inspect_snapshot_neighbors::validate(report, evidence, snapshots)?;
    }
    require_gradient_update(report, evidence)
}

fn require_gradient_update(
    report: &ProducerReport,
    evidence: &GradientSnapshotEvidence,
) -> Result<(), OperationFailure> {
    if report.verb() == "train-step" {
        super::parameter_state::complete_update_evidence(report)
            .map_err(ProducerReportError::into_failure)?;
        let before = report
            .provenance("update_evidence")
            .and_then(|value| value.object_member("before"))
            .ok_or_else(|| OperationFailure::io("producer before state absent"))?;
        if kamerton_contracts::v1::require_producer_sha256_member(before, "parameter_generation_id")
            .map_err(|error| ProducerReportError::from(error).into_failure())?
            != evidence.parameter_generation_id
        {
            return Err(OperationFailure::usage(
                "gradient generation differs from producer before state",
            ));
        }
    } else if report.provenance("update_evidence") != Some(&ProtocolJsonValue::Null)
        || report.provenance("source_state_configuration_sha256") != Some(&ProtocolJsonValue::Null)
        || report.provenance("train_steps") != Some(&ProtocolJsonValue::Array(Box::new([])))
    {
        return Err(OperationFailure::io(
            "backward producer carries update provenance",
        ));
    }
    Ok(())
}

/// Reconstructs the inventory from authenticated TensorPack bytes before adopting gradients.
fn require_gradient_inventory(
    payload: &ProtocolJsonValue,
    bytes: &[u8],
) -> Result<(), OperationFailure> {
    let records = snapshot_inventory::gradients(bytes)
        .map_err(|failure| OperationFailure::io(failure.message))?;
    let declared = |name| payload.object_member(name);
    let closed = payload
        .object_members()
        .is_some_and(|members| members.len() == 3);
    let same_records = declared("records").and_then(|value| canonicalize_protocol_json(value).ok())
        == canonicalize_protocol_json(&records).ok();
    if !closed
        || !same_records
        || declared("records_sha256")
            != Some(&ProtocolJsonValue::String(
                snapshot_json::digest(&records)?.into(),
            ))
    {
        return Err(OperationFailure::io(
            "the gradient snapshot misstates its payload records",
        ));
    }
    Ok(())
}

/// Returns the declared reference and authenticated bytes of one consumed input role.
pub(super) fn authenticated_input<'a>(
    request: &'a EngineRequest,
    authenticated: &'a AuthenticatedInputs,
    role: &str,
) -> Result<Input<'a>, OperationFailure> {
    let reference = request
        .inputs()
        .iter()
        .find(|input| input.name() == role)
        .ok_or_else(|| OperationFailure::usage("a consumed input role is absent"))?;
    let bytes = authenticated
        .bytes(role)
        .ok_or_else(|| OperationFailure::io("a consumed input was not authenticated"))?;
    Ok(Input { bytes, reference })
}

/// Admits the initialization record against the model: semantic refusals are usage errors.
pub(super) fn admit_record(
    record: Input<'_>,
    configuration: &AdmittedConfiguration,
) -> Result<InitializationRecord, OperationFailure> {
    let (bytes, byte_count, sha256) = record.artifact();
    InitializationRecord::admit(
        bytes,
        byte_count,
        sha256,
        configuration.model_configuration(),
    )
    .map_err(record_failure)
}

/// Parses the request-local freeze leaf (PROTOCOL-001 `freeze_selection_leaf`) through the shared
/// contract decoder; every caller maps the refusal to a usage failure.
pub(super) fn freeze_ordinals(bytes: &[u8]) -> Result<Vec<u64>, &'static str> {
    decode_freeze_ordinals(bytes).map_err(|error| match error {
        FreezeLeafDecodeError::Encoding => "freeze selection is not canonical protocol JSON",
        FreezeLeafDecodeError::Selection => {
            "freeze selection must carry exactly canonical decimal frozen_cohort_ordinals"
        }
    })
}

/// Returns whether `text` is a canonical unsigned decimal: `0` or digits without a leading zero.
pub(super) fn is_canonical_decimal(text: &str) -> bool {
    text == "0"
        || (!text.is_empty()
            && !text.starts_with('0')
            && text.bytes().all(|byte| byte.is_ascii_digit()))
}

fn record_failure(error: ConfigurationError) -> OperationFailure {
    match error {
        ConfigurationError::Semantic(_) => OperationFailure::usage(error),
        other => OperationFailure::io(other),
    }
}
