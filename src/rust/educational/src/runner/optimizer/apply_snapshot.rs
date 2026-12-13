//! Authenticated gradient producer and exact snapshot joins before isolated optimizer work.

use super::super::operation_error::OperationFailure;
use super::super::snapshot::producer_report::{artifacts, find, report_envelope, validate_update};
use super::super::snapshot::report_value::{
    array, closed, digest, field, reference, same_content, text,
};
use super::super::snapshot::snapshot_json::{content, object, string};
use crate::configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, ProtocolJsonValue, canonicalize_protocol_json,
};

pub(in crate::runner) struct GradientAuthority {
    pub(in crate::runner) generation: String,
    pub(in crate::runner) fingerprint: String,
    pub(in crate::runner) input: ArtifactReference,
    pub(in crate::runner) target: ArtifactReference,
}

pub(in crate::runner) fn admit(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    report_bytes: &[u8],
    payload: &[u8],
) -> Result<GradientAuthority, OperationFailure> {
    let report =
        super::super::json_parser::parse_json(report_bytes).map_err(OperationFailure::io)?;
    if canonicalize_protocol_json(&report).map_err(OperationFailure::io)? != report_bytes {
        return Err(OperationFailure::io("producer report is not canonical"));
    }
    report_envelope(&report, Some(request))?;
    let verb = text(field(&report, "verb")?)?;
    if !["backward", "backward-from-cache", "train-step"].contains(&verb) {
        return Err(OperationFailure::usage(
            "gradient producer verb is not allowed",
        ));
    }
    let inputs = artifacts(field(&report, "inputs")?)?;
    let outputs = artifacts(field(&report, "outputs")?)?;
    let provenance = provenance(&report)?;
    let snapshot = gradient_snapshot(provenance)?;
    let input = original_input(verb, &inputs, snapshot)?;
    let target = find(&inputs, "target")?.clone();
    let parameters = find(&inputs, "parameters")?;
    for artifact in [&input, &target, parameters] {
        if artifact.contract_id() != kamerton_tensorpack::CONTRACT_ID
            || artifact.media_type() != kamerton_tensorpack::MEDIA_TYPE
        {
            return Err(OperationFailure::io(
                "gradient producer tensor identity invalid",
            ));
        }
    }
    if !same_content(
        parameters,
        super::super::training::training_state::reference(request, "parameters")?,
    ) {
        return Err(OperationFailure::usage(
            "gradient producer parameters differ",
        ));
    }
    let artifact = super::super::training::training_state::reference(request, "gradient_snapshot")?;
    if !same_content(artifact, find(&outputs, "gradient_snapshot")?) {
        return Err(OperationFailure::usage("gradient producer output differs"));
    }
    validate_update(provenance, verb, &inputs, &outputs)?;
    let generation = digest(field(snapshot, "parameter_generation_id")?)?.to_owned();
    if verb == "train-step"
        && field(
            field(field(provenance, "update_evidence")?, "before")?,
            "parameter_generation_id",
        )? != &string(&generation)
    {
        return Err(OperationFailure::usage(
            "gradient and producer source generation differ",
        ));
    }
    let fingerprint = digest(field(snapshot, "parameter_fingerprint_sha256")?)?.to_owned();
    let producer = field(snapshot, "producer_identity")?;
    super::super::snapshot::producer_identity::validate(producer)?;
    let expected = expected_snapshot(
        request,
        configuration,
        (verb, &generation, &fingerprint),
        (&input, &target),
        artifact,
        payload,
        producer.clone(),
    )?;
    validate_snapshot(snapshot, &expected)?;
    Ok(GradientAuthority {
        generation,
        fingerprint,
        input,
        target,
    })
}

fn original_input(
    verb: &str,
    inputs: &[ArtifactReference],
    snapshot: &ProtocolJsonValue,
) -> Result<ArtifactReference, OperationFailure> {
    if verb != "backward-from-cache" {
        return Ok(find(inputs, "input")?.clone());
    }
    snapshot_input(snapshot)
}

pub(in crate::runner) fn snapshot_input(
    snapshot: &ProtocolJsonValue,
) -> Result<ArtifactReference, OperationFailure> {
    let originals = array(field(snapshot, "input_artifact_identities")?)?;
    if originals.len() != 1 {
        return Err(OperationFailure::usage(
            "cached gradient original input required",
        ));
    }
    let value = &originals[0];
    closed(
        value,
        &["name", "contract_id", "media_type", "byte_count", "sha256"],
    )?;
    if field(value, "name")? != &string("input") {
        return Err(OperationFailure::usage(
            "cached gradient original input role differs",
        ));
    }
    let mut members = value
        .object_members()
        .ok_or_else(|| OperationFailure::io("original input object required"))?
        .to_vec();
    // This path only adapts content identity to the existing phase port; it is never read.
    members.push(("path".into(), string("lineage-input")));
    reference(&ProtocolJsonValue::Object(members.into_boxed_slice()))
}

pub(in crate::runner) fn provenance(
    report: &ProtocolJsonValue,
) -> Result<&ProtocolJsonValue, OperationFailure> {
    let value = field(report, "provenance")?;
    closed(
        value,
        &[
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        ],
    )?;
    if !array(field(value, "train_steps")?)?.is_empty()
        || field(value, "selftest")? != &ProtocolJsonValue::Null
    {
        return Err(OperationFailure::io("gradient producer provenance invalid"));
    }
    Ok(value)
}

fn gradient_snapshot(
    provenance: &ProtocolJsonValue,
) -> Result<&ProtocolJsonValue, OperationFailure> {
    let snapshots = array(field(provenance, "snapshots")?)?;
    let matches = snapshots
        .iter()
        .filter(|snapshot| {
            field(snapshot, "snapshot_identity")
                .and_then(|identity| field(identity, "type"))
                .is_ok_and(|value| value == &string("gradient_snapshot_v1"))
        })
        .collect::<Vec<_>>();
    if matches.len() != 1 || snapshots.len() != 1 {
        return Err(OperationFailure::usage(
            "exactly one gradient snapshot is required",
        ));
    }
    Ok(matches[0])
}

pub(in crate::runner) fn validate_snapshot(
    snapshot: &ProtocolJsonValue,
    expected: &ProtocolJsonValue,
) -> Result<(), OperationFailure> {
    let names = expected
        .object_members()
        .ok_or_else(|| OperationFailure::failed("snapshot projection absent"))?
        .iter()
        .map(|(name, _)| name.as_ref())
        .collect::<Vec<_>>();
    closed(snapshot, &names)?;
    let inventory = field(snapshot, "payload_inventory_identity")?;
    closed(inventory, &["artifact", "records", "records_sha256"])?;
    let expected_inventory = field(expected, "payload_inventory_identity")?;
    for name in ["records", "records_sha256"] {
        if canonicalize_protocol_json(field(inventory, name)?).map_err(OperationFailure::io)?
            != canonicalize_protocol_json(field(expected_inventory, name)?)
                .map_err(OperationFailure::failed)?
        {
            return Err(OperationFailure::io(
                "gradient record inventory differs from authenticated payload",
            ));
        }
    }
    if canonicalize_protocol_json(snapshot).map_err(OperationFailure::io)?
        != canonicalize_protocol_json(expected).map_err(OperationFailure::failed)?
    {
        return Err(OperationFailure::usage(
            "gradient snapshot identity or inventory differs",
        ));
    }
    Ok(())
}

fn expected_snapshot(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    (verb, generation, fingerprint): (&str, &str, &str),
    (input, target): (&ArtifactReference, &ArtifactReference),
    artifact: &ArtifactReference,
    payload: &[u8],
    producer: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, OperationFailure> {
    let decisions = kamerton_contracts::v1::consumed_versions::read("rust_educational")
        .map_err(OperationFailure::failed)?;
    let records = super::super::snapshot::snapshot_inventory::gradients(payload)
        .map_err(OperationFailure::io)?;
    let execution = field(request.configuration(), "execution_configuration")?.clone();
    Ok(object(vec![
        ("protocol_versions", decisions.protocol),
        ("file_format_versions", decisions.formats),
        ("spec_versions", decisions.spec),
        (
            "configuration_sha256",
            string(configuration.configuration_sha256()),
        ),
        (
            "parameter_inventory_sha256",
            string(super::super::snapshot::snapshot_inventory::parameters(
                configuration.model_configuration(),
            )?),
        ),
        ("parameter_generation_id", string(generation)),
        ("parameter_fingerprint_sha256", string(fingerprint)),
        ("optimizer_state_identity", ProtocolJsonValue::Null),
        ("prng_identity", ProtocolJsonValue::Null),
        (
            "input_artifact_identities",
            super::super::snapshot::snapshot_json::array([content(input)]),
        ),
        ("target_artifact_identity", content(target)),
        (
            "execution_identities",
            object(vec![
                ("requested_execution", execution.clone()),
                ("resolved_execution", execution),
            ]),
        ),
        ("producer_identity", producer),
        (
            "snapshot_identity",
            object(vec![
                ("producer_verb", string(verb)),
                ("phase", string("backward")),
                ("type", string("gradient_snapshot_v1")),
                ("payload_artifact_name", string("gradient_snapshot")),
            ]),
        ),
        (
            "payload_inventory_identity",
            object(vec![
                ("artifact", content(artifact)),
                (
                    "records_sha256",
                    string(super::super::snapshot::snapshot_json::digest(&records)?),
                ),
                ("records", records),
            ]),
        ),
    ]))
}
