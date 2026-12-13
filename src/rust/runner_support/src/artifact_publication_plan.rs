//! Immutable request-bound destinations for one artifact publication.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, ExecutionConfiguration,
    OutputDeclaration,
};
use kamerton_cryptography::is_lowercase_sha256_hex;

use super::{ArtifactPublicationError, ArtifactPublicationErrorCode, artifact_publication_path};

/// Request declaration and contained native destinations authenticated before publication.
#[derive(Clone, Debug)]
pub struct ArtifactPublicationPlan {
    output_directory: PathBuf,
    report_relative_path: PathBuf,
    expected_outputs: Box<[ArtifactPublicationTarget]>,
    contract_id: Box<str>,
    request_id: Box<str>,
    request_sha256: Box<str>,
    verb: Box<str>,
    requested_execution: ExecutionConfiguration,
    inputs: Box<[ArtifactReference]>,
}

impl ArtifactPublicationPlan {
    /// Resolves one request-relative output plan and binds it to the request digest.
    ///
    /// The request's output directory must already exist. The report and every declared output
    /// must be distinct, contained below that directory, and free of symbolic-link ancestry.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal for a noncanonical digest or artifact identity, a missing output
    /// directory, path escape, symbolic-link traversal, or colliding output identity.
    pub fn resolve(
        request_path: impl AsRef<Path>,
        report_path: impl AsRef<Path>,
        request_sha256: impl Into<Box<str>>,
        request: &EngineRequest,
    ) -> Result<Self, ArtifactPublicationError> {
        let request_sha256 = request_sha256.into();
        if !is_lowercase_sha256_hex(&request_sha256) {
            return Err(output_mismatch(
                "request identity must be lowercase SHA-256",
            ));
        }
        if request.contract_id() != ENGINE_PROTOCOL_CONTRACT_ID {
            return Err(output_mismatch("request contract identity is unsupported"));
        }

        let request_directory =
            artifact_publication_path::request_directory(request_path.as_ref())?;
        let output_directory = artifact_publication_path::resolve_declared_path(
            &request_directory,
            request.output_directory(),
        )?;
        let output_directory =
            artifact_publication_path::admit_output_directory(&output_directory)?;
        let report_destination = artifact_publication_path::absolute_path(report_path.as_ref())?;
        let report_relative_path = artifact_publication_path::contained_relative_path(
            &output_directory,
            &report_destination,
            "report path escapes output_directory",
        )?;

        let expected_outputs = resolve_outputs(
            &request_directory,
            &output_directory,
            &report_relative_path,
            request.expected_outputs(),
        )?;
        Ok(Self {
            output_directory,
            report_relative_path,
            expected_outputs,
            contract_id: request.contract_id().into(),
            request_id: request.request_id().into(),
            request_sha256,
            verb: request.verb().into(),
            requested_execution: request.requested_execution().clone(),
            inputs: request.inputs().into(),
        })
    }

    pub(super) fn output_directory(&self) -> &Path {
        &self.output_directory
    }

    pub(super) fn report_relative_path(&self) -> &Path {
        &self.report_relative_path
    }

    pub(super) fn expected_outputs(&self) -> &[ArtifactPublicationTarget] {
        &self.expected_outputs
    }

    pub(super) fn contract_id(&self) -> &str {
        &self.contract_id
    }

    pub(super) fn request_id(&self) -> &str {
        &self.request_id
    }

    pub(super) fn request_sha256(&self) -> &str {
        &self.request_sha256
    }

    pub(super) fn verb(&self) -> &str {
        &self.verb
    }

    pub(super) const fn requested_execution(&self) -> &ExecutionConfiguration {
        &self.requested_execution
    }

    pub(super) fn inputs(&self) -> &[ArtifactReference] {
        &self.inputs
    }
}

#[derive(Clone, Debug)]
pub(super) struct ArtifactPublicationTarget {
    declaration: OutputDeclaration,
    relative_path: PathBuf,
}

impl ArtifactPublicationTarget {
    pub(super) const fn declaration(&self) -> &OutputDeclaration {
        &self.declaration
    }

    pub(super) fn relative_path(&self) -> &Path {
        &self.relative_path
    }
}

fn resolve_outputs(
    request_directory: &Path,
    output_directory: &Path,
    report_relative_path: &Path,
    declarations: &[OutputDeclaration],
) -> Result<Box<[ArtifactPublicationTarget]>, ArtifactPublicationError> {
    let mut names = BTreeSet::new();
    let mut paths = BTreeSet::from([report_relative_path.to_path_buf()]);
    let mut targets = Vec::with_capacity(declarations.len());
    for declaration in declarations {
        validate_declaration(declaration)?;
        if !names.insert(declaration.name()) {
            return Err(output_mismatch("declared output names must be unique"));
        }
        let destination = artifact_publication_path::resolve_declared_path(
            request_directory,
            declaration.path(),
        )?;
        let relative_path = artifact_publication_path::contained_relative_path(
            output_directory,
            &destination,
            "declared output path escapes output_directory",
        )?;
        if !paths.insert(relative_path.clone()) {
            return Err(output_mismatch(
                "report and declared output paths must be distinct",
            ));
        }
        targets.push(ArtifactPublicationTarget {
            declaration: declaration.clone(),
            relative_path,
        });
    }
    Ok(targets.into_boxed_slice())
}

fn validate_declaration(declaration: &OutputDeclaration) -> Result<(), ArtifactPublicationError> {
    if !is_artifact_name(declaration.name())
        || !is_contract_id(declaration.contract_id())
        || !is_media_type(declaration.media_type())
        || !is_declared_path(declaration.path())
    {
        return Err(output_mismatch(
            "declared output identity fields are not canonical",
        ));
    }
    Ok(())
}

/// Returns whether a name matches the closed protocol artifact grammar.
#[must_use]
pub fn is_artifact_name(value: &str) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes[0].is_ascii_lowercase()
        && bytes[1..]
            .iter()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'_')
}

/// Returns whether an identity has the canonical namespace and contract version.
#[must_use]
pub fn is_contract_id(value: &str) -> bool {
    let Some((namespace_and_name, version)) = value.rsplit_once(':') else {
        return false;
    };
    let Some(name) = namespace_and_name.strip_prefix("kamerton:") else {
        return false;
    };
    is_artifact_name(name) && is_contract_version(version)
}

fn is_contract_version(value: &str) -> bool {
    let Some((major, minor)) = value.split_once('.') else {
        return false;
    };
    is_canonical_decimal(major) && is_canonical_decimal(minor)
}

fn is_canonical_decimal(value: &str) -> bool {
    !value.is_empty()
        && value.bytes().all(|byte| byte.is_ascii_digit())
        && (value == "0" || !value.starts_with('0'))
}

/// Returns whether a media type has the closed type/subtype token grammar.
#[must_use]
pub fn is_media_type(value: &str) -> bool {
    let Some((type_name, subtype)) = value.split_once('/') else {
        return false;
    };
    is_media_token(type_name) && is_media_token(subtype)
}

/// Returns whether a declared path is nonempty and contains no NUL.
#[must_use]
pub fn is_declared_path(value: &str) -> bool {
    !value.trim().is_empty() && !value.contains('\0')
}

fn is_media_token(value: &str) -> bool {
    !value.is_empty()
        && (value.as_bytes()[0].is_ascii_lowercase() || value.as_bytes()[0].is_ascii_digit())
        && value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'+' | b'-')
        })
}

fn output_mismatch(message: &'static str) -> ArtifactPublicationError {
    ArtifactPublicationError::new(ArtifactPublicationErrorCode::OutputSetMismatch, message)
        .for_invalid_request()
}
