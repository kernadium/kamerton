//! Filesystem staging and recovery behind the runner publication operation.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};

use kamerton_cryptography::{Sha256, sha256_hex_eq_constant_time};

use super::artifact_publication::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationReceipt,
};
use super::artifact_publication_bytes::{BytePublicationRequest, BytePublicationSource};
use super::artifact_publication_path::{ensure_safe_parent, path_error, reject_symlink_ancestors};

const TRANSFER_BUFFER_BYTE_COUNT: usize = 64 * 1024;
const STAGING_NAME_ATTEMPT_COUNT: usize = 16;
static STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);
type PublicationResult<T> = Result<T, ArtifactPublicationError>;

pub(super) fn publish(
    mut request: BytePublicationRequest<'_>,
) -> PublicationResult<ArtifactPublicationReceipt> {
    let mut transaction = PublicationTransaction::new(request.output_directory);
    let result = execute(&mut transaction, &mut request.outputs, &mut request.report);
    match result {
        Ok(()) => Ok(ArtifactPublicationReceipt::Completed),
        Err(error) => Err(transaction.recover(error)),
    }
}

fn execute(
    transaction: &mut PublicationTransaction,
    outputs: &mut [BytePublicationSource<'_>],
    report: &mut BytePublicationSource<'_>,
) -> PublicationResult<()> {
    for output in outputs {
        transaction.stage_output(output)?;
    }
    transaction.stage_report(report)?;
    transaction.preflight()?;
    transaction.publish_all()
}

struct PublicationTransaction {
    output_directory: PathBuf,
    outputs: Vec<StagedArtifact>,
    report: Option<StagedArtifact>,
}

impl PublicationTransaction {
    fn new(output_directory: PathBuf) -> Self {
        Self {
            output_directory,
            outputs: Vec::new(),
            report: None,
        }
    }

    fn stage_output(&mut self, source: &mut BytePublicationSource<'_>) -> PublicationResult<()> {
        let artifact = stage(&self.output_directory, source)?;
        self.outputs.push(artifact);
        Ok(())
    }

    fn stage_report(&mut self, source: &mut BytePublicationSource<'_>) -> PublicationResult<()> {
        self.report = Some(stage(&self.output_directory, source)?);
        Ok(())
    }

    fn preflight(&self) -> PublicationResult<()> {
        for artifact in &self.outputs {
            preflight(artifact)?;
        }
        preflight(self.report.as_ref().ok_or_else(|| {
            ArtifactPublicationError::new(
                ArtifactPublicationErrorCode::OutputSetMismatch,
                "report artifact was not staged",
            )
        })?)
    }

    fn publish_all(&mut self) -> PublicationResult<()> {
        for artifact in &mut self.outputs {
            publish_one(artifact)?;
        }
        publish_one(self.report.as_mut().ok_or_else(|| {
            ArtifactPublicationError::new(
                ArtifactPublicationErrorCode::OutputSetMismatch,
                "report artifact was not staged",
            )
        })?)
    }

    fn recover(&mut self, error: ArtifactPublicationError) -> ArtifactPublicationError {
        let mut recovered = error.recovered_published_paths().to_vec();
        let mut manual = error.manual_recovery_paths().to_vec();
        let preserve_outputs = self.report.as_mut().is_some_and(|report| {
            cleanup_artifact(report, &mut recovered, &mut manual);
            report.published
        });
        if preserve_outputs {
            for output in &self.outputs {
                add_unique(&mut manual, output.destination.clone());
            }
        } else {
            for output in &mut self.outputs {
                cleanup_artifact(output, &mut recovered, &mut manual);
            }
        }
        error.with_recovery(recovered, manual)
    }
}

struct StagedArtifact {
    temporary: PathBuf,
    destination: PathBuf,
    byte_count: u64,
    sha256: Box<str>,
    temporary_exists: bool,
    published: bool,
}

fn stage(
    output_directory: &Path,
    source: &mut BytePublicationSource<'_>,
) -> PublicationResult<StagedArtifact> {
    reject_symlink_ancestors(output_directory)?;
    let destination = output_directory.join(&source.relative_path);
    ensure_safe_parent(output_directory, &source.relative_path)?;
    let (temporary, destination_stream) = create_temporary(&destination)?;
    let stage_result = copy_exact(
        source.source,
        destination_stream,
        source.byte_count,
        &source.sha256,
    );
    if let Err(error) = stage_result {
        return Err(remove_failed_stage(&temporary, error));
    }
    let artifact = StagedArtifact {
        temporary,
        destination,
        byte_count: source.byte_count,
        sha256: source.sha256.clone(),
        temporary_exists: true,
        published: false,
    };
    Ok(artifact)
}

fn copy_exact(
    source: &mut dyn Read,
    mut destination: File,
    byte_count: u64,
    expected_sha256: &str,
) -> PublicationResult<()> {
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; TRANSFER_BUFFER_BYTE_COUNT];
    let mut remaining = byte_count;
    while remaining != 0 {
        let requested = usize::try_from(remaining.min(buffer.len() as u64))
            .map_err(|_| commit_error("artifact transfer extent overflowed"))?;
        let read = read_some(source, &mut buffer[..requested])
            .map_err(|_| commit_error("artifact source could not be read"))?;
        if read > requested {
            return Err(commit_error(
                "artifact source returned an invalid read extent",
            ));
        }
        if read == 0 {
            return Err(commit_error(
                "artifact source is shorter than its byte count",
            ));
        }
        destination
            .write_all(&buffer[..read])
            .map_err(|_| commit_error("staged artifact could not be written"))?;
        hash.update(&buffer[..read]);
        remaining -= read as u64;
    }
    if read_some(source, &mut buffer[..1])
        .map_err(|_| commit_error("artifact source could not be finalized"))?
        != 0
    {
        return Err(commit_error("artifact source has trailing bytes"));
    }
    destination
        .flush()
        .and_then(|()| destination.sync_all())
        .map_err(|_| commit_error("staged artifact could not be flushed"))?;
    let observed = hash.finalize_hex();
    if !sha256_hex_eq_constant_time(&observed, expected_sha256) {
        return Err(commit_error("artifact source SHA-256 does not match"));
    }
    Ok(())
}

fn create_temporary(destination: &Path) -> PublicationResult<(PathBuf, File)> {
    let parent = destination
        .parent()
        .ok_or_else(|| path_error("artifact destination has no parent"))?;
    let file_name = destination
        .file_name()
        .ok_or_else(|| path_error("artifact destination has no filename"))?;
    for _ in 0..STAGING_NAME_ATTEMPT_COUNT {
        let sequence = STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let mut candidate_name = file_name.to_os_string();
        candidate_name.push(format!(".{}.{}.tmp", process::id(), sequence));
        let candidate = parent.join(candidate_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(_) => return Err(commit_error("temporary sibling could not be created")),
        }
    }
    Err(commit_error(
        "fresh temporary sibling attempts were exhausted",
    ))
}

fn preflight(artifact: &StagedArtifact) -> PublicationResult<()> {
    match fs::symlink_metadata(&artifact.destination) {
        Ok(_) => Err(ArtifactPublicationError::new(
            ArtifactPublicationErrorCode::OutputAlreadyExists,
            "artifact destination must be fresh",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err(commit_error(
            "artifact destination could not be preflighted",
        )),
    }
}

fn publish_one(artifact: &mut StagedArtifact) -> PublicationResult<()> {
    authenticate_path(&artifact.temporary, artifact)?;
    reject_symlink_ancestors(
        artifact
            .destination
            .parent()
            .ok_or_else(|| path_error("artifact destination has no parent"))?,
    )?;
    match fs::hard_link(&artifact.temporary, &artifact.destination) {
        Ok(()) => artifact.published = true,
        Err(error)
            if error.kind() == io::ErrorKind::AlreadyExists
                || fs::symlink_metadata(&artifact.destination).is_ok() =>
        {
            return Err(ArtifactPublicationError::new(
                ArtifactPublicationErrorCode::OutputAlreadyExists,
                "artifact destination lost its create-once race",
            ));
        }
        Err(_) => return Err(commit_error("artifact create-once publication failed")),
    }
    authenticate_path(&artifact.destination, artifact)?;
    fs::remove_file(&artifact.temporary)
        .map_err(|_| commit_error("published artifact temporary link could not be removed"))?;
    artifact.temporary_exists = false;
    Ok(())
}

fn authenticate_path(path: &Path, artifact: &StagedArtifact) -> PublicationResult<()> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|_| commit_error("artifact path is absent during authentication"))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(commit_error(
            "artifact path is not a regular nonsymlink file",
        ));
    }
    let mut source = File::open(path)
        .map_err(|_| commit_error("artifact path could not be opened for authentication"))?;
    let observed = hash_exact_reader(&mut source, artifact.byte_count)?;
    if !sha256_hex_eq_constant_time(&observed, &artifact.sha256) {
        return Err(commit_error("artifact path SHA-256 identity changed"));
    }
    Ok(())
}

fn hash_exact_reader(source: &mut dyn Read, byte_count: u64) -> PublicationResult<String> {
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; TRANSFER_BUFFER_BYTE_COUNT];
    let mut remaining = byte_count;
    while remaining != 0 {
        let requested = usize::try_from(remaining.min(buffer.len() as u64))
            .map_err(|_| commit_error("artifact authentication extent overflowed"))?;
        let read = read_some(source, &mut buffer[..requested])
            .map_err(|_| commit_error("artifact path could not be read"))?;
        if read > requested {
            return Err(commit_error(
                "artifact path returned an invalid read extent",
            ));
        }
        if read == 0 {
            return Err(commit_error("artifact path is shorter than its identity"));
        }
        hash.update(&buffer[..read]);
        remaining -= read as u64;
    }
    if read_some(source, &mut buffer[..1])
        .map_err(|_| commit_error("artifact path could not be finalized"))?
        != 0
    {
        return Err(commit_error("artifact path has trailing bytes"));
    }
    Ok(hash.finalize_hex())
}

fn read_some(source: &mut dyn Read, buffer: &mut [u8]) -> io::Result<usize> {
    loop {
        match source.read(buffer) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            result => return result,
        }
    }
}

fn cleanup_artifact(
    artifact: &mut StagedArtifact,
    recovered: &mut Vec<PathBuf>,
    manual: &mut Vec<PathBuf>,
) -> bool {
    let mut removed = true;
    if artifact.published {
        match remove_authenticated(&artifact.destination, artifact) {
            Ok(was_present) => {
                if was_present {
                    add_unique(recovered, artifact.destination.clone());
                }
                artifact.published = false;
            }
            Err(()) => {
                add_unique(manual, artifact.destination.clone());
                removed = false;
            }
        }
    }
    if artifact.temporary_exists {
        match remove_authenticated(&artifact.temporary, artifact) {
            Ok(_) => artifact.temporary_exists = false,
            Err(()) => {
                add_unique(manual, artifact.temporary.clone());
                removed = false;
            }
        }
    }
    removed
}

fn remove_authenticated(path: &Path, artifact: &StagedArtifact) -> Result<bool, ()> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(_) => return Err(()),
        Ok(_) => {}
    }
    authenticate_path(path, artifact).map_err(|_| ())?;
    fs::remove_file(path).map(|()| true).map_err(|_| ())
}

fn remove_failed_stage(path: &Path, error: ArtifactPublicationError) -> ArtifactPublicationError {
    match fs::symlink_metadata(path) {
        Err(observed) if observed.kind() == io::ErrorKind::NotFound => error,
        Ok(metadata)
            if metadata.is_file()
                && !metadata.file_type().is_symlink()
                && fs::remove_file(path).is_ok() =>
        {
            error
        }
        _ => error.with_recovery(Vec::new(), vec![path.to_path_buf()]),
    }
}

fn add_unique(paths: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !paths.contains(&candidate) {
        paths.push(candidate);
    }
}

fn commit_error(message: &'static str) -> ArtifactPublicationError {
    ArtifactPublicationError::new(ArtifactPublicationErrorCode::OutputCommitFailed, message)
}

#[cfg(test)]
mod when_partial_publication_is_recovered_tests;

#[cfg(test)]
mod when_destination_appears_after_preflight_tests {
    use std::{error::Error, fs};

    use kamerton_cryptography::sha256_hex;

    use super::{ArtifactPublicationErrorCode, StagedArtifact, preflight, publish_one};
    use crate::artifact_publication_typed_test_support::TestDirectory;

    #[test]
    fn should_refuse_hard_link_when_destination_appears_after_preflight()
    -> Result<(), Box<dyn Error>> {
        // Given: an authenticated stage whose destination passes preflight before a racer wins.
        let directory = TestDirectory::new()?;
        let candidate = b"candidate";
        let incumbent = b"incumbent";
        let temporary = directory.path().join("candidate.tmp");
        let destination = directory.path().join("result.bin");
        fs::write(&temporary, candidate)?;
        let mut artifact = StagedArtifact {
            temporary: temporary.clone(),
            destination: destination.clone(),
            byte_count: candidate.len() as u64,
            sha256: sha256_hex(candidate).into_boxed_str(),
            temporary_exists: true,
            published: false,
        };
        preflight(&artifact)?;
        fs::write(&destination, incumbent)?;

        // When: create-once publication reaches the occupied hard-link boundary.
        let observed = publish_one(&mut artifact);

        // Then: the private store reports the race and preserves both incumbent and stage bytes.
        assert_eq!(
            observed.as_ref().map_err(|error| error.code()),
            Err(ArtifactPublicationErrorCode::OutputAlreadyExists)
        );
        assert_eq!(fs::read(destination)?, incumbent);
        assert_eq!(fs::read(temporary)?, candidate);
        assert!(!artifact.published);
        assert!(artifact.temporary_exists);
        Ok(())
    }
}
