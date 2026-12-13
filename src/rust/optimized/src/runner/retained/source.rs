//! Exact original raw-content, payload, generation and train-step phase joins.
use super::{
    ArtifactReference, EngineRequest, OperationFailure, ProtocolJsonValue, array, closed, digest,
    field, find, reference, same_content, string, value_reference,
};

fn original_content(
    value: &ProtocolJsonValue,
    name: &str,
) -> Result<ArtifactReference, OperationFailure> {
    closed(
        value,
        &["name", "contract_id", "media_type", "byte_count", "sha256"],
    )?;
    let mut fields = value
        .object_members()
        .ok_or_else(|| OperationFailure::io("content object absent"))?
        .to_vec();
    fields.push(("path".into(), string("lineage-only")));
    let reference = value_reference(&ProtocolJsonValue::Object(fields.into_boxed_slice()))?;
    if reference.name() != name
        || reference.contract_id() != kamerton_tensorpack::CONTRACT_ID
        || reference.media_type() != kamerton_tensorpack::MEDIA_TYPE
    {
        return Err(OperationFailure::usage("raw original role/format differs"));
    }
    Ok(reference)
}

pub(super) struct SourceJoin {
    pub(super) input: ArtifactReference,
    pub(super) target: Option<ArtifactReference>,
    pub(super) generation: String,
    pub(super) fingerprint: String,
}

pub(super) fn source_join(
    request: &EngineRequest,
    snapshot: &ProtocolJsonValue,
    evidence: &ProtocolJsonValue,
    original_inputs: &[ArtifactReference],
    original_outputs: &[ArtifactReference],
    verb: &str,
    cache: bool,
) -> Result<SourceJoin, OperationFailure> {
    let role = if cache {
        "activation_cache"
    } else {
        "gradient_snapshot"
    };
    let originals = array(field(snapshot, "input_artifact_identities")?)?;
    if originals.len() != 1 {
        return Err(OperationFailure::usage(
            "one original raw input identity required",
        ));
    }
    let input = original_content(&originals[0], "input")?;
    let target = (!cache)
        .then(|| original_content(field(snapshot, "target_artifact_identity")?, "target"))
        .transpose()?;
    if verb != "backward-from-cache" && !same_content(&input, find(original_inputs, "input")?) {
        return Err(OperationFailure::usage(
            "snapshot raw content differs from producer request",
        ));
    }
    if let Some(target) = &target
        && !same_content(target, find(original_inputs, "target")?)
    {
        return Err(OperationFailure::usage(
            "snapshot raw target differs from producer request",
        ));
    }
    validate_payload_source(request, original_inputs, original_outputs, role)?;
    let generation = digest(field(snapshot, "parameter_generation_id")?)?.to_owned();
    let fingerprint = digest(field(snapshot, "parameter_fingerprint_sha256")?)?.to_owned();
    if verb == "train-step"
        && field(
            field(field(evidence, "update_evidence")?, "before")?,
            "parameter_generation_id",
        )? != &string(&generation)
    {
        return Err(OperationFailure::usage(
            "gradient generation differs from update source",
        ));
    }
    Ok(SourceJoin {
        input,
        target,
        generation,
        fingerprint,
    })
}

fn validate_payload_source(
    request: &EngineRequest,
    original_inputs: &[ArtifactReference],
    original_outputs: &[ArtifactReference],
    role: &str,
) -> Result<(), OperationFailure> {
    if !same_content(reference(request, role)?, find(original_outputs, role)?) {
        return Err(OperationFailure::usage(
            "saved payload differs from original producer output",
        ));
    }
    if request.verb() != "dump-activations"
        && !same_content(
            reference(request, "parameters")?,
            find(original_inputs, "parameters")?,
        )
    {
        return Err(OperationFailure::usage("producer master bytes differ"));
    }
    Ok(())
}
