//! Shared representation controls; no producer, engine, or numerical authority is selected here.

use super::GradientSnapshotRecord;
use crate::v1::{
    ArtifactReference, ProtocolJsonValue, SnapshotRecordValues,
    consumed_versions::ConsumedVersions,
    project_snapshot_record,
    snapshot_json::{array, content, object, string},
    validate_snapshot_header,
};
use std::error::Error;

fn record() -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let artifact = |name: &str| {
        ArtifactReference::new(
            name.into(),
            "kamerton:tensorpack:1.0".into(),
            "application/vnd.kamerton.tensorpack.v1".into(),
            format!("{name}.tpk").into(),
            "8".into(),
            "a".repeat(64).into(),
        )
    };
    let execution = object(
        [
            "engine_id",
            "backend_id",
            "provider_id",
            "configuration_id",
            "target_id",
            "device_id",
            "master_dtype",
            "compute_dtype",
            "accumulation_dtype",
            "storage_dtype",
            "materialization_permission",
        ]
        .into_iter()
        .map(|name| (name, string("synthetic")))
        .collect(),
    );
    Ok(project_snapshot_record(SnapshotRecordValues {
        versions: ConsumedVersions {
            protocol: object(vec![("engine", string("protocol_v1"))]),
            spec: object(vec![("graph", string("graph_v1"))]),
            formats: object(vec![("tensorpack", string("tensorpack_v1"))]),
        },
        configuration_sha256: &"e".repeat(64),
        parameter_inventory_sha256: "f".repeat(64),
        generation: &"1".repeat(64),
        fingerprint: &"2".repeat(64),
        inputs: array([content(&artifact("input"))]),
        target: content(&artifact("target")),
        execution,
        producer: ProtocolJsonValue::Null,
        tuple: (
            "backward",
            "backward",
            "gradient_snapshot_v1",
            "gradient_snapshot",
        ),
        artifact: &artifact("gradient_snapshot"),
        records: array([]),
    })?)
}

fn replace(value: &mut ProtocolJsonValue, name: &str, replacement: ProtocolJsonValue) {
    if let ProtocolJsonValue::Object(fields) = value {
        for (key, value) in fields.iter_mut() {
            if key.as_ref() == name {
                *value = replacement.clone();
            }
        }
    }
}

#[test]
fn should_refuse_unknown_digest_header_when_the_current_cache_tag_is_unchanged()
-> Result<(), Box<dyn Error>> {
    // Given: a valid current snapshot; the cache format label is not a compatibility selector.
    let mut current = record()?;
    replace(
        &mut current,
        "snapshot_identity",
        object(vec![
            ("producer_verb", string("forward")),
            ("phase", string("forward")),
            ("type", string("activation_cache_v1")),
            ("payload_artifact_name", string("activation_cache")),
        ]),
    );
    assert!(validate_snapshot_header(&current).is_ok());
    // When: unknown digest members replace the three required semantic maps.
    let ProtocolJsonValue::Object(members) = &mut current else {
        return Err("snapshot object absent".into());
    };
    for (name, value) in members.iter_mut() {
        let foreign = match name.as_ref() {
            "spec_versions" => Some("unknown_spec_digest"),
            "file_format_versions" => Some("unknown_format_digest"),
            "protocol_versions" => Some("unknown_protocol_digest"),
            _ => None,
        };
        if let Some(foreign) = foreign {
            *name = foreign.into();
            *value = string("b".repeat(64));
        }
    }
    // Then: same-tag foreign shapes refuse before payload admission, without a second reader.
    assert!(matches!(
        validate_snapshot_header(&current),
        Err(crate::v1::SuccessfulProducerReportDecodeError::Malformed(
            "snapshot header fields differ"
        ))
    ));
    Ok(())
}

#[test]
fn should_preserve_opaque_generation_and_original_input_target_content()
-> Result<(), Box<dyn Error>> {
    // Given: a syntactically closed header with deliberately distinct transaction/content IDs.
    let value = record()?;
    // When: validation and backend-free representation decoding consume those exact fields.
    assert!(validate_snapshot_header(&value).is_ok());
    let facts = GradientSnapshotRecord::decode(&value).map_err(|error| format!("{error:?}"))?;
    // Then: decoding does not select producer authority, invent a fingerprint, or replace inputs.
    assert_eq!(facts.parameter_generation_id.as_ref(), "1".repeat(64));
    assert_eq!(facts.parameter_fingerprint_sha256.as_ref(), "2".repeat(64));
    assert_eq!(facts.input.name.as_ref(), "input");
    assert_eq!(facts.target.name.as_ref(), "target");
    Ok(())
}

#[test]
fn should_refuse_malformed_header_and_content_representation() -> Result<(), Box<dyn Error>> {
    // Given: each independently malformed required header field or nested identity.
    // When: the closed decoder receives each null substitution or unrecognized field.
    // Then: malformed required values and unknown fields cannot be silently discarded.
    for name in [
        "protocol_versions",
        "parameter_generation_id",
        "execution_identities",
        "snapshot_identity",
    ] {
        let mut changed = record()?;
        replace(&mut changed, name, ProtocolJsonValue::Null);
        assert!(validate_snapshot_header(&changed).is_err());
    }
    for name in [
        "input_artifact_identities",
        "target_artifact_identity",
        "parameter_fingerprint_sha256",
    ] {
        let mut changed = record()?;
        replace(&mut changed, name, ProtocolJsonValue::Null);
        assert!(GradientSnapshotRecord::decode(&changed).is_err());
    }
    let mut changed = record()?;
    if let ProtocolJsonValue::Object(fields) = &mut changed {
        let mut more = fields.to_vec();
        more.push(("unknown".into(), ProtocolJsonValue::Null));
        *fields = more.into_boxed_slice();
    }
    assert!(validate_snapshot_header(&changed).is_err());
    Ok(())
}
