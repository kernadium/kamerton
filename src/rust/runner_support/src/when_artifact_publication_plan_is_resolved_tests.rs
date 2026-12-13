//! Behavioral tests for request-bound artifact publication plans.

use std::{
    error::Error,
    fs, io,
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};

use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues, OutputDeclaration,
};

use super::{ArtifactPublicationErrorCode, ArtifactPublicationPlan};

static TEST_DIRECTORY_SEQUENCE: AtomicU64 = AtomicU64::new(0);
const REQUEST_SHA256: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

#[test]
fn should_bind_contained_destinations_when_request_plan_is_valid() -> Result<(), Box<dyn Error>> {
    // Given: one request-relative output root, nested result, and distinct report path.
    let directory = TestDirectory::new()?;
    let output_directory = directory.path().join("outputs");
    fs::create_dir(&output_directory)?;
    let request = request_with_outputs(vec![output(
        "result",
        "kamerton:test_result:1.0",
        "application/json",
        "outputs/nested/result.json",
    )]);

    // When: the runner resolves native destinations against the request directory.
    let plan = ArtifactPublicationPlan::resolve(
        directory.path().join("request.json"),
        output_directory.join("report.json"),
        REQUEST_SHA256,
        &request,
    )?;

    // Then: only contained relative destinations and the exact request identity are retained.
    assert_eq!(plan.output_directory(), output_directory);
    assert_eq!(plan.report_relative_path(), Path::new("report.json"));
    assert_eq!(
        plan.expected_outputs()[0].relative_path(),
        Path::new("nested/result.json")
    );
    assert_eq!(plan.request_sha256(), REQUEST_SHA256);
    Ok(())
}

#[test]
fn should_refuse_plan_when_report_or_output_escapes_root() -> Result<(), Box<dyn Error>> {
    // Given: an existing output root and one declaration escaping to its request directory.
    let directory = TestDirectory::new()?;
    let output_directory = directory.path().join("outputs");
    fs::create_dir(&output_directory)?;
    let escaping_output = request_with_outputs(vec![output(
        "result",
        "kamerton:test_result:1.0",
        "application/json",
        "outside.json",
    )]);
    let contained_output = request_with_outputs(vec![output(
        "result",
        "kamerton:test_result:1.0",
        "application/json",
        "outputs/result.json",
    )]);

    // When: output and report escape cases are independently resolved.
    let output_error = ArtifactPublicationPlan::resolve(
        directory.path().join("request.json"),
        output_directory.join("report.json"),
        REQUEST_SHA256,
        &escaping_output,
    );
    let report_error = ArtifactPublicationPlan::resolve(
        directory.path().join("request.json"),
        directory.path().join("report.json"),
        REQUEST_SHA256,
        &contained_output,
    );

    // Then: neither escape can mint a publication plan.
    assert_eq!(
        publication_code(output_error),
        Err(ArtifactPublicationErrorCode::PathEscape)
    );
    assert_eq!(
        publication_code(report_error),
        Err(ArtifactPublicationErrorCode::PathEscape)
    );
    Ok(())
}

#[test]
fn should_refuse_plan_when_output_identity_or_destination_collides() -> Result<(), Box<dyn Error>> {
    // Given: duplicate output names, duplicate output paths, and report/output path collision.
    let directory = TestDirectory::new()?;
    let output_directory = directory.path().join("outputs");
    fs::create_dir(&output_directory)?;
    let duplicate_names = request_with_outputs(vec![
        output(
            "same",
            "kamerton:test_result:1.0",
            "application/json",
            "outputs/a",
        ),
        output(
            "same",
            "kamerton:test_result:1.0",
            "application/json",
            "outputs/b",
        ),
    ]);
    let duplicate_paths = request_with_outputs(vec![
        output(
            "first",
            "kamerton:test_result:1.0",
            "application/json",
            "outputs/a",
        ),
        output(
            "second",
            "kamerton:test_result:1.0",
            "application/json",
            "outputs/a",
        ),
    ]);
    let report_collision = request_with_outputs(vec![output(
        "result",
        "kamerton:test_result:1.0",
        "application/json",
        "outputs/report.json",
    )]);

    // When: each ambiguous identity is resolved before any source is staged.
    let cases = [duplicate_names, duplicate_paths, report_collision];
    let errors = cases.map(|request| {
        ArtifactPublicationPlan::resolve(
            directory.path().join("request.json"),
            output_directory.join("report.json"),
            REQUEST_SHA256,
            &request,
        )
        .map(|_| ())
        .map_err(|error| error.code())
    });

    // Then: every ambiguity is the same stable output-set refusal.
    assert_eq!(
        errors,
        [
            Err(ArtifactPublicationErrorCode::OutputSetMismatch),
            Err(ArtifactPublicationErrorCode::OutputSetMismatch),
            Err(ArtifactPublicationErrorCode::OutputSetMismatch),
        ]
    );
    Ok(())
}

#[test]
fn should_refuse_plan_when_output_declaration_is_noncanonical() -> Result<(), Box<dyn Error>> {
    // Given: adjacent invalid artifact name, contract, media type, and request digest values.
    let directory = TestDirectory::new()?;
    let output_directory = directory.path().join("outputs");
    fs::create_dir(&output_directory)?;
    let declarations = [
        output(
            "Bad",
            "kamerton:test_result:1.0",
            "application/json",
            "outputs/a",
        ),
        output(
            "result",
            "foreign:test:1.0",
            "application/json",
            "outputs/a",
        ),
        output(
            "result",
            "kamerton:test_result:1.0",
            "Application/json",
            "outputs/a",
        ),
    ];

    // When: each invalid declaration and a noncanonical digest are offered for admission.
    let declaration_codes = declarations.map(|declaration| {
        ArtifactPublicationPlan::resolve(
            directory.path().join("request.json"),
            output_directory.join("report.json"),
            REQUEST_SHA256,
            &request_with_outputs(vec![declaration]),
        )
        .map(|_| ())
        .map_err(|error| error.code())
    });
    let digest_code = ArtifactPublicationPlan::resolve(
        directory.path().join("request.json"),
        output_directory.join("report.json"),
        "A".repeat(64),
        &request_with_outputs(Vec::new()),
    )
    .map(|_| ())
    .map_err(|error| error.code());

    // Then: declaration and digest identities fail before filesystem staging.
    assert_eq!(
        declaration_codes,
        [
            Err(ArtifactPublicationErrorCode::OutputSetMismatch),
            Err(ArtifactPublicationErrorCode::OutputSetMismatch),
            Err(ArtifactPublicationErrorCode::OutputSetMismatch),
        ]
    );
    assert_eq!(
        digest_code,
        Err(ArtifactPublicationErrorCode::OutputSetMismatch)
    );
    Ok(())
}

// Requires POSIX symlink creation (std::os::unix::fs::symlink) on Unix targets.
#[cfg(unix)]
#[test]
fn should_refuse_plan_when_output_directory_is_symbolic_link() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::symlink;

    // Given: an output_directory declaration resolving through a symbolic link.
    let directory = TestDirectory::new()?;
    let real_output = directory.path().join("real-output");
    fs::create_dir(&real_output)?;
    symlink(&real_output, directory.path().join("outputs"))?;
    let request = request_with_outputs(Vec::new());

    // When: the request-bound plan admits its output root.
    let observed = ArtifactPublicationPlan::resolve(
        directory.path().join("request.json"),
        real_output.join("report.json"),
        REQUEST_SHA256,
        &request,
    );

    // Then: symlink ancestry is refused before report publication.
    assert_eq!(
        publication_code(observed),
        Err(ArtifactPublicationErrorCode::PathEscape)
    );
    Ok(())
}

fn request_with_outputs(expected_outputs: Vec<OutputDeclaration>) -> EngineRequest {
    EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "request-1".into(),
        verb: "forward".into(),
        output_directory: "outputs".into(),
        requested_execution: exact_execution(),
        allow_substitution: false,
        configuration: kamerton_contracts::v1::ProtocolJsonValue::Object(Box::new([])),
        inputs: Box::new([]),
        expected_outputs: expected_outputs.into_boxed_slice(),
    })
}

fn output(name: &str, contract: &str, media_type: &str, path: &str) -> OutputDeclaration {
    OutputDeclaration::new(name.into(), contract.into(), media_type.into(), path.into())
}

fn publication_code<T>(
    observed: Result<T, super::ArtifactPublicationError>,
) -> Result<(), ArtifactPublicationErrorCode> {
    observed.map(|_| ()).map_err(|error| error.code())
}

struct TestDirectory {
    path: PathBuf,
}

impl TestDirectory {
    fn new() -> io::Result<Self> {
        let sequence = TEST_DIRECTORY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kamerton-rust-publication-plan-{}-{sequence}",
            process::id()
        ));
        fs::create_dir(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn exact_execution() -> kamerton_contracts::v1::ExecutionConfiguration {
    // The existing educational FP32 request fixture is data here, not an engine dependency.
    kamerton_contracts::v1::educational_fp32_execution()
}
