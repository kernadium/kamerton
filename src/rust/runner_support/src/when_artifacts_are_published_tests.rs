//! Behavioral tests for create-once report-last artifact publication.

use std::{
    error::Error,
    fs,
    io::{self, Cursor, Read},
    path::Path,
    sync::{Arc, Barrier},
    thread,
};

use kamerton_cryptography::sha256_hex;

use super::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationReceipt,
    artifact_publication::publish_authenticated_bytes as publish_artifacts,
    artifact_publication_bytes::{
        BytePublicationRequest as ArtifactPublicationRequest,
        BytePublicationSource as ArtifactPublicationSource,
    },
    artifact_publication_typed_test_support::TestDirectory,
};

#[test]
fn should_publish_outputs_and_report_when_complete_set_is_authenticated()
-> Result<(), Box<dyn Error>> {
    // Given: two ordered exact outputs and one canonical report commit marker.
    let directory = TestDirectory::new()?;
    let first_bytes = [1_u8, 2, 3];
    let second_bytes = [4_u8, 5];
    let report_bytes = br#"{"outputs":["first","second"]}"#;
    let mut first = Cursor::new(first_bytes);
    let mut second = Cursor::new(second_bytes);
    let mut report = Cursor::new(report_bytes);
    let outputs = vec![
        exact_source("first.bin", &first_bytes, &mut first)?,
        exact_source("nested/second.bin", &second_bytes, &mut second)?,
    ];
    let request = ArtifactPublicationRequest::new(
        directory.path(),
        outputs,
        exact_source("report.json", report_bytes, &mut report)?,
    )?;

    // When: runner publication commits the complete staged set.
    let observed = publish_artifacts(request)?;

    // Then: exact bytes are visible, report is committed, and no staging file remains.
    assert_eq!(observed, ArtifactPublicationReceipt::Completed);
    assert_eq!(fs::read(directory.path().join("first.bin"))?, first_bytes);
    assert_eq!(
        fs::read(directory.path().join("nested/second.bin"))?,
        second_bytes
    );
    assert_eq!(
        fs::read(directory.path().join("report.json"))?,
        report_bytes
    );
    assert!(!contains_temporary_file(directory.path())?);
    Ok(())
}

#[test]
fn should_publish_report_only_when_outcome_has_no_outputs() -> Result<(), Box<dyn Error>> {
    // Given: one authenticated non-success report with no result artifacts.
    let directory = TestDirectory::new()?;
    let report_bytes = br#"{"status":"failed"}"#;
    let mut report = Cursor::new(report_bytes);
    let request = ArtifactPublicationRequest::new(
        directory.path(),
        Vec::new(),
        exact_source("report.json", report_bytes, &mut report)?,
    )?;

    // When: report-only publication crosses the create-once boundary.
    let observed = publish_artifacts(request)?;

    // Then: the report is the sole final file and no private stage remains.
    assert_eq!(observed, ArtifactPublicationReceipt::Completed);
    assert_eq!(
        fs::read(directory.path().join("report.json"))?,
        report_bytes
    );
    assert_eq!(recursive_file_count(directory.path())?, 1);
    Ok(())
}

#[test]
fn should_publish_nothing_when_report_destination_is_occupied() -> Result<(), Box<dyn Error>> {
    // Given: a complete candidate set whose report destination contains incumbent bytes.
    let directory = TestDirectory::new()?;
    let incumbent = [9_u8];
    fs::write(directory.path().join("report.json"), incumbent)?;
    let output_bytes = [1_u8];
    let report_bytes = [2_u8];
    let mut output = Cursor::new(output_bytes);
    let mut report = Cursor::new(report_bytes);
    let request = ArtifactPublicationRequest::new(
        directory.path(),
        vec![exact_source("output.bin", &output_bytes, &mut output)?],
        exact_source("report.json", &report_bytes, &mut report)?,
    )?;

    // When: preflight checks every final destination before the first publication.
    let observed = publish_artifacts(request);

    // Then: the occupied report is preserved and no output or temporary sibling escapes.
    assert_code(&observed, ArtifactPublicationErrorCode::OutputAlreadyExists);
    assert_eq!(fs::read(directory.path().join("report.json"))?, incumbent);
    assert!(!directory.path().join("output.bin").exists());
    assert_eq!(recursive_file_count(directory.path())?, 1);
    Ok(())
}

#[test]
fn should_publish_nothing_when_nested_output_destination_is_occupied() -> Result<(), Box<dyn Error>>
{
    // Given: a complete candidate set whose nested output destination contains incumbent bytes.
    let directory = TestDirectory::new()?;
    let occupied_parent = directory.path().join("nested");
    fs::create_dir(&occupied_parent)?;
    let incumbent = [9_u8];
    fs::write(occupied_parent.join("output.bin"), incumbent)?;
    let output_bytes = [1_u8];
    let report_bytes = [2_u8];
    let mut output = Cursor::new(output_bytes);
    let mut report = Cursor::new(report_bytes);
    let request = ArtifactPublicationRequest::new(
        directory.path(),
        vec![exact_source(
            "nested/output.bin",
            &output_bytes,
            &mut output,
        )?],
        exact_source("report.json", &report_bytes, &mut report)?,
    )?;

    // When: preflight reaches the occupied nested output before checking the report.
    let observed = publish_artifacts(request);

    // Then: the nested incumbent is preserved and no report or temporary sibling escapes.
    assert_code(&observed, ArtifactPublicationErrorCode::OutputAlreadyExists);
    assert_eq!(fs::read(occupied_parent.join("output.bin"))?, incumbent);
    assert!(!directory.path().join("report.json").exists());
    assert_eq!(recursive_file_count(directory.path())?, 1);
    Ok(())
}

#[test]
fn should_clean_all_stages_when_later_source_identity_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: three transactions whose second source is short, trailing, or digest-mismatched.
    let directory = TestDirectory::new()?;
    let cases = [
        ("short", vec![2_u8], 2_u64, sha256_hex(&[2_u8])),
        ("trailing", vec![2_u8, 3], 1_u64, sha256_hex(&[2_u8])),
        ("digest", vec![2_u8], 1_u64, "0".repeat(64)),
    ];

    // When: each candidate stages a valid first output before reaching its invalid source.
    for (name, bytes, byte_count, digest) in cases {
        let case_directory = directory.path().join(name);
        fs::create_dir(&case_directory)?;
        let first_bytes = [1_u8];
        let report_bytes = [3_u8];
        let mut first = Cursor::new(first_bytes);
        let mut invalid = Cursor::new(bytes);
        let mut report = Cursor::new(report_bytes);
        let outputs = vec![
            exact_source("first.bin", &first_bytes, &mut first)?,
            ArtifactPublicationSource::new("second.bin", byte_count, digest, &mut invalid)?,
        ];
        let request = ArtifactPublicationRequest::new(
            &case_directory,
            outputs,
            exact_source("report.json", &report_bytes, &mut report)?,
        )?;
        let observed = publish_artifacts(request);

        // Then: the typed commit refusal leaves neither final nor staged bytes for that case.
        assert_code(&observed, ArtifactPublicationErrorCode::OutputCommitFailed);
        assert_eq!(recursive_file_count(&case_directory)?, 0);
    }
    Ok(())
}

#[test]
fn should_return_typed_refusal_when_source_violates_read_contract() -> Result<(), Box<dyn Error>> {
    // Given: a source that reports reading more bytes than the supplied destination buffer.
    let directory = TestDirectory::new()?;
    let report_bytes = [2_u8];
    let mut output = OverreportingReader;
    let mut report = Cursor::new(report_bytes);
    let request = ArtifactPublicationRequest::new(
        directory.path(),
        vec![ArtifactPublicationSource::new(
            "output.bin",
            1,
            sha256_hex(&[1_u8]),
            &mut output,
        )?],
        exact_source("report.json", &report_bytes, &mut report)?,
    )?;

    // When: bounded staging receives the impossible read extent.
    let observed = publish_artifacts(request);

    // Then: it returns a typed commit failure rather than indexing beyond its buffer.
    assert_code(&observed, ArtifactPublicationErrorCode::OutputCommitFailed);
    assert_eq!(recursive_file_count(directory.path())?, 0);
    Ok(())
}

#[test]
fn should_bound_source_reads_when_artifact_is_large_and_fragmented() -> Result<(), Box<dyn Error>> {
    // Given: a nonseekable source larger than two transfer buffers and a tiny report.
    let directory = TestDirectory::new()?;
    let output_bytes = vec![0x5a; (64 * 1024 * 2) + 17];
    let report_bytes = [7_u8];
    let mut output = FragmentedReader::new(output_bytes.clone(), 4093);
    let mut report = Cursor::new(report_bytes);
    let request = ArtifactPublicationRequest::new(
        directory.path(),
        vec![exact_source("output.bin", &output_bytes, &mut output)?],
        exact_source("report.json", &report_bytes, &mut report)?,
    )?;

    // When: the transaction stages, rereads, and publishes the exact source.
    let observed = publish_artifacts(request)?;

    // Then: reads remain bounded and the full published byte identity is exact.
    assert_eq!(observed, ArtifactPublicationReceipt::Completed);
    assert!((1..=64 * 1024).contains(&output.maximum_requested_byte_count()));
    assert_eq!(fs::read(directory.path().join("output.bin"))?, output_bytes);
    Ok(())
}

#[test]
fn should_refuse_entire_plan_when_destinations_collide() -> Result<(), Box<dyn Error>> {
    // Given: one output and the report claiming the same normalized relative destination.
    let directory = TestDirectory::new()?;
    let output_bytes = [1_u8];
    let report_bytes = [2_u8];
    let mut output = Cursor::new(output_bytes);
    let mut report = Cursor::new(report_bytes);
    let outputs = vec![exact_source("same.bin", &output_bytes, &mut output)?];

    // When: publication-plan admission compares every destination before staging.
    let observed = ArtifactPublicationRequest::new(
        directory.path(),
        outputs,
        exact_source("./same.bin", &report_bytes, &mut report)?,
    );

    // Then: the set mismatch is typed and the output directory remains untouched.
    assert_eq!(
        observed.as_ref().map(|_| ()).map_err(|error| error.code()),
        Err(ArtifactPublicationErrorCode::OutputSetMismatch)
    );
    assert_eq!(recursive_file_count(directory.path())?, 0);
    Ok(())
}

#[test]
fn should_select_one_complete_winner_when_publishers_race() -> Result<(), Box<dyn Error>> {
    // Given: two complete byte sets racing for the same fresh output and report destinations.
    let directory = TestDirectory::new()?;
    let barrier = Arc::new(Barrier::new(2));
    let workers = [1_u8, 2]
        .into_iter()
        .map(|value| {
            let output_directory = directory.path().to_path_buf();
            let start = Arc::clone(&barrier);
            thread::spawn(move || publish_contender(&output_directory, value, &start))
        })
        .collect::<Vec<_>>();

    // When: both create-once transactions finish.
    let mut all_joined = true;
    let mut results = Vec::new();
    for worker in workers {
        match worker.join() {
            Ok(result) => results.push(result),
            Err(_) => all_joined = false,
        }
    }

    // Then: exactly one whole set commits and the loser cannot mix or replace its bytes.
    assert!(all_joined);
    assert_eq!(results.len(), 2);
    assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
    assert_eq!(
        results
            .iter()
            .filter_map(|result| result.as_ref().err().map(ArtifactPublicationError::code))
            .collect::<Vec<_>>(),
        [ArtifactPublicationErrorCode::OutputAlreadyExists]
    );
    let output = fs::read(directory.path().join("output.bin"))?;
    let report = fs::read(directory.path().join("report.json"))?;
    assert_eq!(output, report);
    assert!(output == br#"{"winner":1}"# || output == br#"{"winner":2}"#);
    assert!(!contains_temporary_file(directory.path())?);
    Ok(())
}

// Requires POSIX symlink creation (std::os::unix::fs::symlink) on Unix targets.
#[cfg(unix)]
#[test]
fn should_refuse_publication_when_destination_parent_is_symlink() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    // Given: a normalized relative destination whose contained parent is a symbolic link.
    let directory = TestDirectory::new()?;
    let outside = TestDirectory::new()?;
    symlink(outside.path(), directory.path().join("linked"))?;
    let output_bytes = [1_u8];
    let report_bytes = [2_u8];
    let mut output = Cursor::new(output_bytes);
    let mut report = Cursor::new(report_bytes);
    let request = ArtifactPublicationRequest::new(
        directory.path(),
        vec![exact_source(
            "linked/output.bin",
            &output_bytes,
            &mut output,
        )?],
        exact_source("report.json", &report_bytes, &mut report)?,
    )?;

    // When: publication resolves the destination parent at the filesystem boundary.
    let observed = publish_artifacts(request);

    // Then: path traversal is typed and no bytes are written through the link.
    assert_code(&observed, ArtifactPublicationErrorCode::PathEscape);
    assert_eq!(recursive_file_count(outside.path())?, 0);
    assert!(!directory.path().join("report.json").exists());
    Ok(())
}

fn exact_source<'a>(
    relative_path: &str,
    expected_bytes: &[u8],
    source: &'a mut dyn Read,
) -> Result<ArtifactPublicationSource<'a>, ArtifactPublicationError> {
    ArtifactPublicationSource::new(
        relative_path,
        expected_bytes.len() as u64,
        sha256_hex(expected_bytes),
        source,
    )
}

fn assert_code(
    observed: &Result<ArtifactPublicationReceipt, ArtifactPublicationError>,
    expected: ArtifactPublicationErrorCode,
) {
    assert_eq!(
        observed.as_ref().map_err(|error| error.code()),
        Err(expected)
    );
}

fn publish_contender(
    output_directory: &Path,
    value: u8,
    start: &Barrier,
) -> Result<ArtifactPublicationReceipt, ArtifactPublicationError> {
    let bytes = format!(r#"{{"winner":{value}}}"#).into_bytes();
    let mut output = Cursor::new(&bytes);
    let mut report = Cursor::new(&bytes);
    let request = ArtifactPublicationRequest::new(
        output_directory,
        vec![exact_source("output.bin", &bytes, &mut output)?],
        exact_source("report.json", &bytes, &mut report)?,
    )?;
    start.wait();
    publish_artifacts(request)
}

fn recursive_file_count(root: &Path) -> io::Result<usize> {
    let mut count = 0;
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.is_dir() && !path.is_symlink() {
            count += recursive_file_count(&path)?;
        } else if path.is_file() {
            count += 1;
        }
    }
    Ok(count)
}

fn contains_temporary_file(root: &Path) -> io::Result<bool> {
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if path.is_dir() && !path.is_symlink() {
            if contains_temporary_file(&path)? {
                return Ok(true);
            }
        } else if path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().ends_with(".tmp"))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

struct FragmentedReader {
    bytes: Vec<u8>,
    position: usize,
    fragment_byte_count: usize,
    maximum_requested_byte_count: usize,
}

impl FragmentedReader {
    fn new(bytes: Vec<u8>, fragment_byte_count: usize) -> Self {
        Self {
            bytes,
            position: 0,
            fragment_byte_count,
            maximum_requested_byte_count: 0,
        }
    }

    const fn maximum_requested_byte_count(&self) -> usize {
        self.maximum_requested_byte_count
    }
}

impl Read for FragmentedReader {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.maximum_requested_byte_count = self.maximum_requested_byte_count.max(buffer.len());
        let available = self.bytes.len().saturating_sub(self.position);
        let copied = available.min(buffer.len()).min(self.fragment_byte_count);
        buffer[..copied].copy_from_slice(&self.bytes[self.position..self.position + copied]);
        self.position += copied;
        Ok(copied)
    }
}

struct OverreportingReader;

impl Read for OverreportingReader {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        Ok(buffer.len() + 1)
    }
}
