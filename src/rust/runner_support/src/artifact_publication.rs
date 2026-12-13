//! Typed byte transaction for runner-owned artifact publication.

use core::fmt;
use std::{
    io::{Cursor, Read},
    path::PathBuf,
};

use kamerton_contracts::v1::{EngineReport, serialize_report};
use kamerton_cryptography::sha256_hex;

use super::{
    ArtifactPublicationPlan,
    artifact_publication_bytes::{BytePublicationRequest, BytePublicationSource},
    artifact_publication_store, artifact_report_binding,
};

/// One named result byte stream supplied to an authenticated publication plan.
pub struct ArtifactPublicationSource<'a> {
    pub(super) name: Box<str>,
    pub(super) source: &'a mut dyn Read,
}

impl<'a> ArtifactPublicationSource<'a> {
    /// Borrows one result stream without accepting caller-controlled destination metadata.
    #[must_use]
    pub fn new(name: impl Into<Box<str>>, source: &'a mut dyn Read) -> Self {
        Self {
            name: name.into(),
            source,
        }
    }

    /// Returns the declared output role supplied with this stream.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// Unit result proving the complete set and its report commit marker were published.
#[must_use]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArtifactPublicationReceipt {
    /// Every output was authenticated and the report was published last.
    Completed,
}

/// Stable typed classification for one publication refusal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArtifactPublicationErrorCode {
    /// A destination is absolute, escaping, non-UTF-8, or traverses a symbolic link.
    PathEscape,
    /// A final destination was already occupied at preflight or create-once publication.
    OutputAlreadyExists,
    /// Staging, verification, or create-once publication failed.
    OutputCommitFailed,
    /// Transaction-owned bytes could not be removed safely after failure.
    OutputCleanupFailed,
    /// The report, output set, destination identities, or declared byte identities disagree.
    OutputSetMismatch,
}

/// One publication refusal plus exact recovery evidence.
#[derive(Debug)]
pub struct ArtifactPublicationError {
    code: ArtifactPublicationErrorCode,
    message: Box<str>,
    invalid_request: bool,
    recovered_published_paths: Box<[PathBuf]>,
    manual_recovery_paths: Box<[PathBuf]>,
}

impl ArtifactPublicationError {
    pub(super) fn new(code: ArtifactPublicationErrorCode, message: impl Into<Box<str>>) -> Self {
        Self {
            code,
            message: message.into(),
            invalid_request: false,
            recovered_published_paths: Box::new([]),
            manual_recovery_paths: Box::new([]),
        }
    }

    pub(super) fn for_invalid_request(mut self) -> Self {
        self.invalid_request = true;
        self
    }

    pub(super) fn with_recovery(
        mut self,
        recovered_published_paths: Vec<PathBuf>,
        manual_recovery_paths: Vec<PathBuf>,
    ) -> Self {
        if !manual_recovery_paths.is_empty() {
            self.code = ArtifactPublicationErrorCode::OutputCleanupFailed;
        }
        self.recovered_published_paths = recovered_published_paths.into_boxed_slice();
        self.manual_recovery_paths = manual_recovery_paths.into_boxed_slice();
        self
    }

    /// Returns the stable refusal classification.
    #[must_use]
    pub const fn code(&self) -> ArtifactPublicationErrorCode {
        self.code
    }

    /// Returns whether the refusal originated in the request declaration rather than I/O.
    #[must_use]
    pub const fn invalid_request(&self) -> bool {
        self.invalid_request
    }

    /// Returns transaction-owned final paths removed during recovery.
    #[must_use]
    pub fn recovered_published_paths(&self) -> &[PathBuf] {
        &self.recovered_published_paths
    }

    /// Returns paths that could not be authenticated or removed automatically.
    #[must_use]
    pub fn manual_recovery_paths(&self) -> &[PathBuf] {
        &self.manual_recovery_paths
    }
}

impl fmt::Display for ArtifactPublicationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ArtifactPublicationError {}

/// Publishes a request-bound, typed result set and its canonical report commit marker.
///
/// Result sources contribute only a declared role and bytes. Destinations and artifact metadata
/// come from the authenticated request plan, while lengths and digests come from the typed report.
/// The operation validates their exact ordered join, serializes the report itself, authenticates
/// every stream, preflights all destinations, and publishes the report last.
///
/// # Errors
///
/// Returns a typed refusal when the request/report identities, outcome payload, capability result,
/// ordered output set, source bytes, or destinations disagree, or when create-once publication or
/// authenticated cleanup fails.
pub fn publish_artifacts(
    plan: &ArtifactPublicationPlan,
    report: &EngineReport,
    sources: Vec<ArtifactPublicationSource<'_>>,
    engine: super::PublicationEngineBinding<'_>,
) -> Result<ArtifactPublicationReceipt, ArtifactPublicationError> {
    artifact_report_binding::validate_report(plan, report, &sources, engine)?;

    let mut byte_outputs = Vec::with_capacity(sources.len());
    for ((source, target), reference) in sources
        .into_iter()
        .zip(plan.expected_outputs())
        .zip(report.outputs())
    {
        let byte_count = artifact_report_binding::parse_byte_count(reference.byte_count())
            .ok_or_else(|| {
                ArtifactPublicationError::new(
                    ArtifactPublicationErrorCode::OutputSetMismatch,
                    "report output byte count is not canonical",
                )
            })?;
        byte_outputs.push(BytePublicationSource::new(
            target.relative_path(),
            byte_count,
            reference.sha256(),
            source.source,
        )?);
    }

    let report_bytes = serialize_report(report).map_err(|_| {
        ArtifactPublicationError::new(
            ArtifactPublicationErrorCode::OutputSetMismatch,
            "typed report could not be serialized canonically",
        )
    })?;
    let report_sha256 = sha256_hex(&report_bytes);
    let mut report_source = Cursor::new(report_bytes);
    let report_byte_count = u64::try_from(report_source.get_ref().len()).map_err(|_| {
        ArtifactPublicationError::new(
            ArtifactPublicationErrorCode::OutputSetMismatch,
            "canonical report exceeds the publication extent",
        )
    })?;
    let report = BytePublicationSource::new(
        plan.report_relative_path(),
        report_byte_count,
        report_sha256,
        &mut report_source,
    )?;
    let request = BytePublicationRequest::new(plan.output_directory(), byte_outputs, report)?;
    publish_authenticated_bytes(request)
}

/// Stages, verifies, and publishes one internally authenticated byte set with the report last.
///
/// All destinations are preflighted before the first create-once publication. A failure triggers
/// authenticated best-effort cleanup of transaction-owned paths; an absent report means the set is
/// uncommitted. Portable filesystems do not provide a common directory-fsync guarantee.
///
/// # Errors
///
/// Returns a typed path, source-identity, destination-collision, commit, or cleanup refusal.
pub(super) fn publish_authenticated_bytes(
    request: BytePublicationRequest<'_>,
) -> Result<ArtifactPublicationReceipt, ArtifactPublicationError> {
    artifact_publication_store::publish(request)
}
