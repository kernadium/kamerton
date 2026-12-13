//! Exact original cache producer/build, content and inventory joins before native authority restoration.

use super::super::operation_error::OperationFailure;
use super::super::snapshot::producer_report::{artifacts, find, report_envelope};
use super::super::snapshot::report_value::{array, digest, field, same_content, text};
use crate::configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, ProtocolJsonValue, canonicalize_protocol_json,
};

pub(in crate::runner) struct CacheAuthority {
    pub(in crate::runner) generation: String,
    pub(in crate::runner) fingerprint: String,
    pub(in crate::runner) input: ArtifactReference,
    pub(in crate::runner) snapshot: ProtocolJsonValue,
}

pub(in crate::runner) fn admit(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    report_bytes: &[u8],
    payload: &[u8],
    producer: ProtocolJsonValue,
) -> Result<CacheAuthority, OperationFailure> {
    let report =
        super::super::json_parser::parse_json(report_bytes).map_err(OperationFailure::io)?;
    if canonicalize_protocol_json(&report).map_err(OperationFailure::io)? != report_bytes {
        return Err(OperationFailure::io(
            "cache producer report is not canonical",
        ));
    }
    report_envelope(&report, Some(request))?;
    let verb = text(field(&report, "verb")?)?;
    if verb != "forward" {
        return Err(OperationFailure::usage(
            "cache authority must be the original forward report",
        ));
    }
    let inputs = artifacts(field(&report, "inputs")?)?;
    let outputs = artifacts(field(&report, "outputs")?)?;
    let provenance = super::super::optimizer::apply_snapshot::provenance(&report)?;
    for name in ["update_evidence", "source_state_configuration_sha256"] {
        if field(provenance, name)? != &ProtocolJsonValue::Null {
            return Err(OperationFailure::io(
                "cache report has unrelated state evidence",
            ));
        }
    }
    let snapshots = array(field(provenance, "snapshots")?)?;
    if snapshots.len() != 1 {
        return Err(OperationFailure::usage(
            "one complete cache snapshot required",
        ));
    }
    let snapshot = &snapshots[0];
    let input = super::super::optimizer::apply_snapshot::snapshot_input(snapshot)?;
    let artifact = super::super::training::training_state::reference(request, "activation_cache")?;
    if !same_content(artifact, find(&outputs, "activation_cache")?) {
        return Err(OperationFailure::usage("cache report output differs"));
    }
    require_source_inputs(request, &inputs, &input)?;
    let generation = digest(field(snapshot, "parameter_generation_id")?)?.to_owned();
    let fingerprint = digest(field(snapshot, "parameter_fingerprint_sha256")?)?.to_owned();
    require_producer_identity(snapshot, &producer)?;
    // Dump's null workload cannot replace the immutable producer snapshot's configuration.
    let originating_configuration = if request.verb() == "dump-activations" {
        digest(field(snapshot, "configuration_sha256")?)?
    } else {
        configuration.configuration_sha256()
    };
    let expected = super::super::snapshot::gradient_snapshot::project_graph(
        request,
        (configuration, originating_configuration),
        super::super::snapshot::gradient_snapshot::GradientSnapshotBinding {
            generation: &generation,
            fingerprint: &fingerprint,
            payload,
            artifact,
        },
        producer,
        true,
        &input,
        None,
    )?;
    super::super::optimizer::apply_snapshot::validate_snapshot(snapshot, &expected)?;
    Ok(CacheAuthority {
        generation,
        fingerprint,
        input,
        snapshot: snapshot.clone(),
    })
}

fn require_source_inputs(
    request: &EngineRequest,
    inputs: &[ArtifactReference],
    input: &ArtifactReference,
) -> Result<(), OperationFailure> {
    if input.contract_id() != kamerton_tensorpack::CONTRACT_ID
        || input.media_type() != kamerton_tensorpack::MEDIA_TYPE
    {
        return Err(OperationFailure::io("cache original input format differs"));
    }
    if !same_content(input, find(inputs, "input")?) {
        return Err(OperationFailure::usage(
            "cache original input differs from producer",
        ));
    }
    if request.verb() == "backward-from-cache"
        && !same_content(
            super::super::training::training_state::reference(request, "parameters")?,
            find(inputs, "parameters")?,
        )
    {
        return Err(OperationFailure::usage("cache producer parameters differ"));
    }
    Ok(())
}

fn require_producer_identity(
    snapshot: &ProtocolJsonValue,
    producer: &ProtocolJsonValue,
) -> Result<(), OperationFailure> {
    let actual = field(snapshot, "producer_identity")?;
    super::super::snapshot::producer_identity::validate(actual)?;
    if canonicalize_protocol_json(actual).map_err(OperationFailure::io)?
        != canonicalize_protocol_json(producer).map_err(OperationFailure::failed)?
    {
        return Err(OperationFailure::usage(
            "cache implementation/build differs",
        ));
    }
    Ok(())
}
