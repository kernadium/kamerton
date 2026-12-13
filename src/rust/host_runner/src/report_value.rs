//! Strict borrowed inspection of authenticated current-report objects.

use super::operation_error::OperationFailure;
use kamerton_contracts::v1::{ArtifactReference, ProtocolJsonValue};

/// Borrows one required member without interpreting engine policy.
pub fn field<'value>(
    value: &'value ProtocolJsonValue,
    name: &str,
) -> Result<&'value ProtocolJsonValue, OperationFailure> {
    value
        .object_members()
        .and_then(|members| members.iter().find(|(key, _)| key.as_ref() == name))
        .map(|(_, value)| value)
        .ok_or_else(|| OperationFailure::io("producer object member absent"))
}

/// Requires exact caller-supplied object membership.
pub fn closed(value: &ProtocolJsonValue, names: &[&str]) -> Result<(), OperationFailure> {
    let members = value
        .object_members()
        .ok_or_else(|| OperationFailure::io("producer object required"))?;
    if members.len() != names.len()
        || members
            .iter()
            .any(|(name, _)| !names.contains(&name.as_ref()))
    {
        return Err(OperationFailure::io("producer object is not closed"));
    }
    Ok(())
}

/// Borrows a required string.
pub fn text(value: &ProtocolJsonValue) -> Result<&str, OperationFailure> {
    if let ProtocolJsonValue::String(text) = value {
        Ok(text)
    } else {
        Err(OperationFailure::io("producer string required"))
    }
}

/// Borrows a required array.
pub fn array(value: &ProtocolJsonValue) -> Result<&[ProtocolJsonValue], OperationFailure> {
    if let ProtocolJsonValue::Array(values) = value {
        Ok(values)
    } else {
        Err(OperationFailure::io("producer array required"))
    }
}

/// Requires one lowercase SHA-256 string.
pub fn digest(value: &ProtocolJsonValue) -> Result<&str, OperationFailure> {
    let value = text(value)?;
    if !kamerton_cryptography::is_lowercase_sha256_hex(value) {
        return Err(OperationFailure::io("producer digest invalid"));
    }
    Ok(value)
}

/// Decodes the exact canonical six-field artifact reference.
pub fn reference(value: &ProtocolJsonValue) -> Result<ArtifactReference, OperationFailure> {
    closed(
        value,
        &[
            "name",
            "contract_id",
            "media_type",
            "path",
            "byte_count",
            "sha256",
        ],
    )?;
    let count = text(field(value, "byte_count")?)?;
    if count
        .parse::<u64>()
        .ok()
        .is_none_or(|number| number == 0 || number.to_string() != count)
    {
        return Err(OperationFailure::io("producer artifact extent invalid"));
    }
    let name = text(field(value, "name")?)?;
    let path = text(field(value, "path")?)?;
    let contract = text(field(value, "contract_id")?)?;
    let media = text(field(value, "media_type")?)?;
    if !kamerton_runner_support::is_artifact_name(name)
        || !kamerton_runner_support::is_declared_path(path)
        || !kamerton_runner_support::is_contract_id(contract)
        || !kamerton_runner_support::is_media_type(media)
    {
        return Err(OperationFailure::io("producer artifact identity invalid"));
    }
    Ok(ArtifactReference::new(
        name.into(),
        contract.into(),
        media.into(),
        path.into(),
        count.into(),
        digest(field(value, "sha256")?)?.into(),
    ))
}

/// Compares logical role plus exact payload identity, deliberately not transport path.
pub fn same_content(left: &ArtifactReference, right: &ArtifactReference) -> bool {
    left.name() == right.name() && same_payload(left, right)
}

/// Compares exact payload identity without inferring generation authority from content.
pub fn same_payload(left: &ArtifactReference, right: &ArtifactReference) -> bool {
    left.contract_id() == right.contract_id()
        && left.media_type() == right.media_type()
        && left.byte_count() == right.byte_count()
        && left.sha256() == right.sha256()
}

/// Requires a closed persisted content projection to match the exact supplied artifact.
pub fn require_content(
    value: &ProtocolJsonValue,
    expected: &ArtifactReference,
    mismatch: &str,
) -> Result<(), OperationFailure> {
    closed(
        value,
        &["name", "contract_id", "media_type", "byte_count", "sha256"],
    )?;
    // The persisted content projection omits only path; use the same artifact-field validator.
    let mut members = value
        .object_members()
        .ok_or_else(|| OperationFailure::io("content object required"))?
        .to_vec();
    members.push((
        "path".into(),
        ProtocolJsonValue::String("lineage-only".into()),
    ));
    let actual = reference(&ProtocolJsonValue::Object(members.into_boxed_slice()))?;
    if !same_content(&actual, expected) {
        return Err(OperationFailure::usage(mismatch));
    }
    Ok(())
}
