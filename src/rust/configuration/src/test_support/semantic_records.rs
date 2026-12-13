//! Synthetic metadata mutations for admission refusal controls.

use kamerton_contracts::v1::{
    ProtocolJsonValue, canonicalize_protocol_json,
    consumed_versions::RecordMeaning,
    parse_json,
    snapshot_json::{field, object, string},
};
use std::error::Error;

/// Labeled canonical semantic-record mutations for test admission controls.
pub(super) type SemanticRecordMutations = Vec<(String, Vec<u8>)>;

/// Produces independently reauthenticated missing, unknown, changed-map, and missing-map negatives.
///
/// # Errors
/// Refuses an absent current map or invalid source fixture instead of returning vacuous mutations.
pub fn semantic_record_mutations(
    bytes: &[u8],
    record: RecordMeaning,
) -> Result<SemanticRecordMutations, Box<dyn Error>> {
    let original = parse_json(bytes)?;
    let mut mutations = Vec::new();
    for category in ["spec_versions", "file_format_versions", "protocol_versions"] {
        let map = field(&original, category).ok_or("current map absent")?;
        let fields = map.object_members().ok_or("current map is not an object")?;
        if fields.is_empty() {
            return Err("empty current map".into());
        }
        let mut unknown = fields.to_vec();
        unknown.push(("zzz_unknown".into(), string("unknown_v1")));
        let mut changed = fields.to_vec();
        changed.first_mut().ok_or("empty current map")?.1 = string("foreign_meaning_v1");
        for (label, value) in [
            (
                "missing",
                Some(ProtocolJsonValue::Object(fields[1..].to_vec().into())),
            ),
            ("unknown", Some(ProtocolJsonValue::Object(unknown.into()))),
            ("changed", Some(ProtocolJsonValue::Object(changed.into()))),
        ] {
            mutations.push((
                format!("{category}_{label}"),
                replace(&original, category, value)?,
            ));
        }
    }
    let mut formats = field(&original, "file_format_versions")
        .ok_or("formats absent")?
        .object_members()
        .ok_or("formats absent")?
        .to_vec();
    formats.push(("case_manifest".into(), string("kamerton:case_manifest:1.0")));
    mutations.push((
        "known_unused_format".into(),
        replace(
            &original,
            "file_format_versions",
            Some(ProtocolJsonValue::Object(formats.into())),
        )?,
    ));
    mutations.push((
        "missing_version_maps".into(),
        missing_version_maps(&original, record)?,
    ));
    if mutations.iter().any(|(_, changed)| changed == bytes) {
        return Err("semantic mutation did not change bytes".into());
    }
    Ok(mutations)
}

fn replace(
    original: &ProtocolJsonValue,
    category: &str,
    value: Option<ProtocolJsonValue>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut fields = original
        .object_members()
        .ok_or("record absent")?
        .iter()
        .filter(|(name, _)| name.as_ref() != category)
        .cloned()
        .collect::<Vec<_>>();
    if let Some(value) = value {
        fields.push((category.into(), value));
    }
    Ok(canonicalize_protocol_json(&ProtocolJsonValue::Object(
        fields.into(),
    ))?)
}

fn missing_version_maps(
    original: &ProtocolJsonValue,
    record: RecordMeaning,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut fields = original
        .object_members()
        .ok_or("record absent")?
        .iter()
        .filter(|(name, _)| {
            !["spec_versions", "file_format_versions", "protocol_versions"].contains(&name.as_ref())
        })
        .cloned()
        .collect::<Vec<_>>();
    let unknown_digest = "a".repeat(64);
    let (name, value) = match record {
        RecordMeaning::Initialization => (
            "unknown_version_entry",
            object(vec![
                ("id", string("unknown_id_a")),
                ("revision", ProtocolJsonValue::Number("2".into())),
                ("sha256", string(&unknown_digest)),
            ]),
        ),
        RecordMeaning::NeuronResetEvent => (
            "unknown_digest_map",
            object(vec![
                ("entry_a", string("b".repeat(64))),
                ("entry_b", string(&unknown_digest)),
            ]),
        ),
    };
    fields.push((name.into(), value));
    Ok(canonicalize_protocol_json(&ProtocolJsonValue::Object(
        fields.into(),
    ))?)
}
