//! Authenticated data-artifact references for optimizer fixture templates.

use super::{ProtocolJsonValue, SelftestFixtureError, closed, digest, field, positive, text};

pub(super) fn validate(value: &ProtocolJsonValue) -> Result<(), SelftestFixtureError> {
    closed(
        value,
        &[
            "role",
            "path",
            "contract_id",
            "media_type",
            "byte_count",
            "sha256",
            "provenance",
        ],
    )?;
    identifier(text(field(value, "role")?)?)?;
    positive(field(value, "byte_count")?)?;
    digest(field(value, "sha256")?)?;
    let path = text(field(value, "path")?)?;
    if path.split('/').any(|part| matches!(part, "" | "." | "..")) {
        return Err(SelftestFixtureError(
            "artifact path is not relative and canonical",
        ));
    }
    contract(text(field(value, "contract_id")?)?)?;
    let media = text(field(value, "media_type")?)?;
    let pieces: Vec<_> = media.split('/').collect();
    if pieces.len() != 2 || pieces.iter().any(|part| !media_piece(part)) {
        return Err(SelftestFixtureError("artifact media type invalid"));
    }
    provenance(field(value, "provenance")?)
}

fn provenance(value: &ProtocolJsonValue) -> Result<(), SelftestFixtureError> {
    closed(value, &["producer_id", "input_files", "input_sha256"])?;
    identifier(text(field(value, "producer_id")?)?)?;
    crate::v1::snapshot_decisions::validate_input_files(Some(field(value, "input_files")?))
        .map_err(|_| SelftestFixtureError("artifact input filenames malformed"))?;
    let ProtocolJsonValue::Array(inputs) = field(value, "input_sha256")? else {
        return Err(SelftestFixtureError(
            "artifact provenance inputs must be an array",
        ));
    };
    let mut previous = None;
    for input in inputs {
        let current = digest(input)?;
        if previous.is_some_and(|prior| prior >= current) {
            return Err(SelftestFixtureError(
                "artifact provenance inputs must be sorted unique",
            ));
        }
        previous = Some(current);
    }
    Ok(())
}

fn identifier(value: &str) -> Result<(), SelftestFixtureError> {
    if !value
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        || !value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'_' | b'-' | b'.')
        })
    {
        return Err(SelftestFixtureError("artifact identifier invalid"));
    }
    Ok(())
}

fn media_piece(value: &str) -> bool {
    value
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        && value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'+' | b'-')
        })
}

fn contract(value: &str) -> Result<(), SelftestFixtureError> {
    let parts: Vec<_> = value.split(':').collect();
    if parts.len() != 3 || parts[0] != "kamerton" {
        return Err(SelftestFixtureError("artifact contract invalid"));
    }
    let name = parts[1];
    let valid_name = name.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_');
    if !valid_name || !version(parts[2]) {
        return Err(SelftestFixtureError(
            "artifact contract name or version invalid",
        ));
    }
    Ok(())
}

fn version(value: &str) -> bool {
    let parts: Vec<_> = value.split('.').collect();
    parts.len() == 2
        && parts.iter().all(|part| {
            !part.is_empty()
                && part.bytes().all(|byte| byte.is_ascii_digit())
                && (part.len() == 1 || !part.starts_with('0'))
        })
}
