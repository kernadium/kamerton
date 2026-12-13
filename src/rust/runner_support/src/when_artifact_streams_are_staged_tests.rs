//! Consumer-side stream failures must not leak a partially staged publication.

use std::{
    error::Error,
    fs,
    io::{self, Cursor, Read},
    path::Path,
};

use kamerton_cryptography::sha256_hex;

use crate::{
    ArtifactPublicationErrorCode, ArtifactPublicationReceipt,
    artifact_publication::publish_authenticated_bytes,
    artifact_publication_bytes::{BytePublicationRequest, BytePublicationSource},
    artifact_publication_typed_test_support::TestDirectory,
};

#[test]
fn should_retry_interrupted_source_when_report_observes_only_staged_outputs()
-> Result<(), Box<dyn Error>> {
    // Given: the report reader inspects the directory before its own bytes are staged.
    let directory = TestDirectory::new()?;
    let mut output = Cursor::new(b"result");
    let mut report = InspectingReport {
        root: directory.path(),
        interrupted: false,
        bytes: Cursor::new(b"report"),
    };
    let request = BytePublicationRequest::new(
        directory.path(),
        vec![BytePublicationSource::new(
            "result.bin",
            6,
            sha256_hex(b"result"),
            &mut output,
        )?],
        BytePublicationSource::new("report.json", 6, sha256_hex(b"report"), &mut report)?,
    )?;

    // When: the reader reports Interrupted once, then resumes normally.
    let observed = publish_authenticated_bytes(request)?;

    // Then: neither final was visible while staging; retry completes the exact set without leaks.
    assert_eq!(observed, ArtifactPublicationReceipt::Completed);
    assert!(report.interrupted);
    assert_eq!(fs::read(directory.path().join("result.bin"))?, b"result");
    assert_eq!(fs::read(directory.path().join("report.json"))?, b"report");
    assert_eq!(fs::read_dir(directory.path())?.count(), 3);
    Ok(())
}

#[test]
fn should_clean_earlier_stage_when_report_source_returns_io_failure() -> Result<(), Box<dyn Error>>
{
    // Given: an exact output source precedes a report stream that fails on its first read.
    let directory = TestDirectory::new()?;
    let mut output = Cursor::new(b"result");
    let mut report = FailedReport;
    let request = BytePublicationRequest::new(
        directory.path(),
        vec![BytePublicationSource::new(
            "result.bin",
            6,
            sha256_hex(b"result"),
            &mut output,
        )?],
        BytePublicationSource::new("report.json", 6, sha256_hex(b"report"), &mut report)?,
    )?;

    // When: report staging encounters the real Read error before any final publication.
    let observed = publish_authenticated_bytes(request)
        .err()
        .ok_or("report cannot be read")?;

    // Then: the typed I/O refusal cleans every owned stage without claiming final recovery.
    assert_eq!(
        observed.code(),
        ArtifactPublicationErrorCode::OutputCommitFailed
    );
    assert!(!observed.invalid_request());
    assert!(observed.recovered_published_paths().is_empty());
    assert!(observed.manual_recovery_paths().is_empty());
    assert_eq!(fs::read_dir(directory.path())?.count(), 1);
    Ok(())
}

struct InspectingReport<'a> {
    root: &'a Path,
    interrupted: bool,
    bytes: Cursor<&'static [u8; 6]>,
}

impl Read for InspectingReport<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        assert!(!self.root.join("result.bin").exists());
        assert!(!self.root.join("report.json").exists());
        if !self.interrupted {
            self.interrupted = true;
            return Err(io::ErrorKind::Interrupted.into());
        }
        self.bytes.read(buffer)
    }
}

struct FailedReport;

impl Read for FailedReport {
    fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
        Err(io::ErrorKind::UnexpectedEof.into())
    }
}
