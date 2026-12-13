//! Sealed exact-byte input for the filesystem publication mechanism.

use std::{
    collections::BTreeSet,
    io::Read,
    path::{Component, Path, PathBuf},
};

use kamerton_cryptography::is_lowercase_sha256_hex;

use super::{
    artifact_publication::{ArtifactPublicationError, ArtifactPublicationErrorCode},
    artifact_publication_path,
};

pub(super) struct BytePublicationSource<'a> {
    pub(super) relative_path: PathBuf,
    pub(super) byte_count: u64,
    pub(super) sha256: Box<str>,
    pub(super) source: &'a mut dyn Read,
}

impl<'a> BytePublicationSource<'a> {
    pub(super) fn new(
        relative_path: impl AsRef<Path>,
        byte_count: u64,
        sha256: impl Into<Box<str>>,
        source: &'a mut dyn Read,
    ) -> Result<Self, ArtifactPublicationError> {
        let relative_path = normalize_relative_path(relative_path.as_ref())?;
        let sha256 = sha256.into();
        if !is_lowercase_sha256_hex(&sha256) {
            return Err(ArtifactPublicationError::new(
                ArtifactPublicationErrorCode::OutputSetMismatch,
                "artifact SHA-256 identity is not canonical",
            ));
        }
        Ok(Self {
            relative_path,
            byte_count,
            sha256,
            source,
        })
    }
}

pub(super) struct BytePublicationRequest<'a> {
    pub(super) output_directory: PathBuf,
    pub(super) outputs: Box<[BytePublicationSource<'a>]>,
    pub(super) report: BytePublicationSource<'a>,
}

impl<'a> BytePublicationRequest<'a> {
    pub(super) fn new(
        output_directory: impl AsRef<Path>,
        outputs: Vec<BytePublicationSource<'a>>,
        report: BytePublicationSource<'a>,
    ) -> Result<Self, ArtifactPublicationError> {
        if report.byte_count == 0 {
            return Err(ArtifactPublicationError::new(
                ArtifactPublicationErrorCode::OutputSetMismatch,
                "canonical report bytes must be nonempty",
            ));
        }
        let output_directory =
            artifact_publication_path::admit_output_directory(output_directory.as_ref())?;
        validate_unique_destinations(&outputs, &report)?;
        Ok(Self {
            output_directory,
            outputs: outputs.into_boxed_slice(),
            report,
        })
    }
}

fn validate_unique_destinations(
    outputs: &[BytePublicationSource<'_>],
    report: &BytePublicationSource<'_>,
) -> Result<(), ArtifactPublicationError> {
    let mut destinations = BTreeSet::new();
    destinations.insert(report.relative_path.clone());
    if outputs
        .iter()
        .any(|output| !destinations.insert(output.relative_path.clone()))
    {
        return Err(ArtifactPublicationError::new(
            ArtifactPublicationErrorCode::OutputSetMismatch,
            "output and report destinations must be unique",
        ));
    }
    Ok(())
}

fn normalize_relative_path(path: &Path) -> Result<PathBuf, ArtifactPublicationError> {
    if path.as_os_str().is_empty() || path.to_str().is_none() || path.is_absolute() {
        return Err(path_escape());
    }
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(value) => normalized.push(value),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(path_escape());
            }
        }
    }
    if normalized.as_os_str().is_empty() {
        return Err(path_escape());
    }
    Ok(normalized)
}

fn path_escape() -> ArtifactPublicationError {
    ArtifactPublicationError::new(
        ArtifactPublicationErrorCode::PathEscape,
        "artifact destination must be a contained UTF-8 relative path",
    )
}
