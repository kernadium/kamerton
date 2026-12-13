//! Authenticated source carrier and actual committed report references, outside RUN work.

use super::{
    SessionError,
    wire::{canonical_object, exact_fields, integer, text},
};
use crate::{SourceContext, authenticate_input, read_bounded_request};
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, ProtocolJsonValue, consumed_versions,
    snapshot_json::{field, object, string},
};
use std::path::Path;

/// Authenticates a closed reference to the complete source carrier against compiled facts.
/// # Errors
/// Refuses missing proof, path/extent/digest substitutions or changed consumed semantic versions.
pub fn authenticate_source_binding(
    request_anchor: &Path,
    reference_bytes: &[u8],
    source: &SourceContext,
    engine: &str,
) -> Result<ProtocolJsonValue, SessionError> {
    if reference_bytes.len() > crate::MAXIMUM_REQUEST_BYTE_COUNT {
        return Err(SessionError::Io);
    }
    let reference = canonical_object(reference_bytes)?;
    exact_fields(&reference, &["path", "byte_count", "sha256"])?;
    let path = text(&reference, "path")?;
    let count = integer(&reference, "byte_count")?;
    if path != "source-binding.json"
        || count == 0
        || count > crate::MAXIMUM_REQUEST_BYTE_COUNT as u64
    {
        return Err(SessionError::Io);
    }
    let artifact = ArtifactReference::new(
        "source_binding".into(),
        ENGINE_PROTOCOL_CONTRACT_ID.into(),
        "application/json".into(),
        path.into(),
        count.to_string().into(),
        text(&reference, "sha256")?.into(),
    );
    let bytes = authenticate_input(request_anchor, &artifact).map_err(|_| SessionError::Io)?;
    let carrier = canonical_object(&bytes)?;
    let observed = SourceContext::from_embedded(&bytes).ok_or(SessionError::Io)?;
    if observed.record() != source.record() {
        return Err(SessionError::Io);
    }
    consumed_versions::verify_generation(&carrier, engine).map_err(|_| SessionError::Io)?;
    Ok(carrier)
}

/// Reads the report only after the existing publisher has successfully committed it last.
/// # Errors
/// Refuses absent/nonregular/linked reports and obtains extent/digest from actual retained bytes.
pub fn committed_report_reference(
    request_anchor: &Path,
    report_path: &Path,
) -> Result<ProtocolJsonValue, SessionError> {
    let metadata = std::fs::symlink_metadata(report_path).map_err(|_| SessionError::Io)?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(SessionError::Io);
    }
    let bytes = read_bounded_request(report_path).map_err(|_| SessionError::Io)?;
    let directory = super::super::artifact_publication_path::request_directory(request_anchor)
        .map_err(|_| SessionError::Io)?;
    let absolute = super::super::artifact_publication_path::absolute_path(report_path)
        .map_err(|_| SessionError::Io)?;
    super::super::artifact_publication_path::reject_symlink_ancestors(&absolute)
        .map_err(|_| SessionError::Io)?;
    let relative = absolute
        .strip_prefix(&directory)
        .map_err(|_| SessionError::Io)?;
    let path = relative.to_str().ok_or(SessionError::Io)?;
    let report = canonical_object(&bytes)?;
    if field(&report, "status") != Some(string("success")) {
        return Err(SessionError::Io);
    }
    Ok(object(vec![
        ("name", string("report")),
        ("contract_id", string(ENGINE_PROTOCOL_CONTRACT_ID)),
        ("media_type", string("application/json")),
        ("path", string(path)),
        ("byte_count", string(bytes.len().to_string())),
        ("sha256", string(kamerton_cryptography::sha256_hex(&bytes))),
    ]))
}
