//! Behavioral tests for the public typed artifact-publication operation.

use std::{error::Error, fs, io::Cursor};

use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, serialize_report};
use kamerton_cryptography::sha256_hex;

mod when_fp16_usage_reports_are_bound_tests;

use super::{
    super::{
        ArtifactPublicationErrorCode, ArtifactPublicationPlan, ArtifactPublicationReceipt,
        ArtifactPublicationSource, publish_artifacts,
    },
    artifact_publication_typed_test_support::*,
};

#[test]
fn should_publish_canonical_report_last_when_typed_success_set_matches()
-> Result<(), Box<dyn Error>> {
    // Given: one declared output, its exact report reference, and a request-bound plan.
    let directory = TestDirectory::new()?;
    let output = given_output(
        "result",
        "kamerton:test_result:1.0",
        "application/json",
        "outputs/result.json",
    );
    let request = given_request("forward", vec![output.clone()]);
    let plan = given_plan(&directory, &request)?;
    let output_bytes = br#"{"value":1}"#;
    let report = given_success_report(&request, vec![given_reference(&output, output_bytes)], None);
    let expected_report = serialize_report(&report)?;
    let mut output_source = Cursor::new(output_bytes);

    // When: only the output role and stream cross the public publication boundary.
    let observed = publish_artifacts(
        &plan,
        &report,
        vec![ArtifactPublicationSource::new("result", &mut output_source)],
    )?;

    // Then: request destinations win and the report is the exact RFC 8785 commit marker.
    assert_eq!(observed, ArtifactPublicationReceipt::Completed);
    assert_eq!(
        fs::read(directory.path().join("outputs/result.json"))?,
        output_bytes
    );
    assert_eq!(
        fs::read(directory.path().join("outputs/report.json"))?,
        expected_report
    );
    Ok(())
}

struct PublicationCase {
    directory: TestDirectory,
    plan: ArtifactPublicationPlan,
    report: kamerton_contracts::v1::EngineReport,
}

fn failed_result_publication() -> Result<PublicationCase, Box<dyn Error>> {
    let directory = TestDirectory::new()?;
    let output = given_output(
        "result",
        "kamerton:test_result:1.0",
        "application/json",
        "outputs/result.json",
    );
    let request = given_request("forward", vec![output]);
    let plan = given_plan(&directory, &request)?;
    let report = given_failed_report(&request)?;
    Ok(PublicationCase {
        directory,
        plan,
        report,
    })
}

#[test]
fn should_publish_only_report_when_typed_outcome_is_failure() -> Result<(), Box<dyn Error>> {
    // Given: a failed result for a request that had declared an output.
    let case = failed_result_publication()?;

    // When: the typed non-success report is published without result sources.
    let observed = publish_artifacts(&case.plan, &case.report, Vec::new())?;

    // Then: the report commits alone and no declared result is fabricated.
    assert_eq!(observed, ArtifactPublicationReceipt::Completed);
    assert!(!case.directory.path().join("outputs/result.json").exists());
    assert_eq!(
        fs::read(case.directory.path().join("outputs/report.json"))?,
        serialize_report(&case.report)?
    );
    Ok(())
}

#[test]
fn should_refuse_before_staging_when_output_role_disagrees() -> Result<(), Box<dyn Error>> {
    // Given: a valid typed success report but a source bearing a different output role.
    let directory = TestDirectory::new()?;
    let output = given_output(
        "result",
        "kamerton:test_result:1.0",
        "application/json",
        "outputs/result.json",
    );
    let request = given_request("forward", vec![output.clone()]);
    let plan = given_plan(&directory, &request)?;
    let bytes = [1_u8];
    let report = given_success_report(&request, vec![given_reference(&output, &bytes)], None);
    let mut source = Cursor::new(bytes);

    // When: publication validates the report/declaration/source join.
    let observed = publish_artifacts(
        &plan,
        &report,
        vec![ArtifactPublicationSource::new("wrong", &mut source)],
    );

    // Then: the mismatch is typed and neither output nor report bytes are staged.
    assert_code(&observed, ArtifactPublicationErrorCode::OutputSetMismatch);
    assert!(!directory.path().join("outputs/result.json").exists());
    assert!(!directory.path().join("outputs/report.json").exists());
    Ok(())
}

#[test]
fn should_refuse_before_staging_when_failure_supplies_output_source() -> Result<(), Box<dyn Error>>
{
    // Given: a non-success report accompanied by a caller-provided result stream.
    let case = failed_result_publication()?;
    let mut source = Cursor::new([1_u8]);

    // When: the closed outcome taxonomy is joined to supplied result streams.
    let observed = publish_artifacts(
        &case.plan,
        &case.report,
        vec![ArtifactPublicationSource::new("result", &mut source)],
    );

    // Then: failure cannot launder an output through report-only publication.
    assert_code(&observed, ArtifactPublicationErrorCode::OutputSetMismatch);
    assert!(!case.directory.path().join("outputs/report.json").exists());
    Ok(())
}

#[test]
fn should_refuse_before_staging_when_report_outcome_or_request_identity_disagrees()
-> Result<(), Box<dyn Error>> {
    // Given: reports with a split outcome, foreign request, or substituted execution identity.
    let directory = TestDirectory::new()?;
    let request = given_request("selftest", Vec::new());
    let plan = given_plan(&directory, &request)?;
    let reports = [
        given_status_mismatched_report(&request),
        given_request_mismatched_report(&request),
        given_resolved_mismatched_report(&request),
    ];

    // When: each report is checked against the closed taxonomy and authenticated plan.
    let codes = reports.map(|report| {
        publish_artifacts(&plan, &report, Vec::new())
            .map(|_| ())
            .map_err(|error| error.code())
    });

    // Then: neither malformed envelope can publish its own bytes.
    assert_eq!(
        codes,
        [
            Err(ArtifactPublicationErrorCode::OutputSetMismatch),
            Err(ArtifactPublicationErrorCode::OutputSetMismatch),
            Err(ArtifactPublicationErrorCode::OutputSetMismatch),
        ]
    );
    assert!(!directory.path().join("outputs/report.json").exists());
    Ok(())
}

#[test]
fn should_clean_stages_when_source_bytes_disagree_with_report_digest() -> Result<(), Box<dyn Error>>
{
    // Given: a typed output reference for one byte and a same-length source with other bytes.
    let directory = TestDirectory::new()?;
    let output = given_output(
        "result",
        "kamerton:test_result:1.0",
        "application/json",
        "outputs/result.json",
    );
    let request = given_request("forward", vec![output.clone()]);
    let plan = given_plan(&directory, &request)?;
    let report = given_success_report(&request, vec![given_reference(&output, &[1_u8])], None);
    let mut source = Cursor::new([2_u8]);

    // When: staging authenticates the source against report-owned evidence.
    let observed = publish_artifacts(
        &plan,
        &report,
        vec![ArtifactPublicationSource::new("result", &mut source)],
    );

    // Then: byte disagreement is a commit failure with no visible set or report.
    assert_code(&observed, ArtifactPublicationErrorCode::OutputCommitFailed);
    assert!(!directory.path().join("outputs/result.json").exists());
    assert!(!directory.path().join("outputs/report.json").exists());
    Ok(())
}

const CAPABILITY_EVIDENCE_BYTES: &[u8] = br#"{"probe":true}"#;

fn capability_publication(
    digest_override: Option<&str>,
) -> Result<PublicationCase, Box<dyn Error>> {
    let directory = TestDirectory::new()?;
    let evidence_output = capability_output();
    let request = given_request("capabilities", vec![evidence_output.clone()]);
    let plan = given_plan(&directory, &request)?;
    let reference = given_reference(&evidence_output, CAPABILITY_EVIDENCE_BYTES);
    let digest = digest_override.unwrap_or(reference.sha256());
    let capabilities = given_capabilities(reference.path(), reference.byte_count(), digest)?;
    let report = given_success_report(&request, vec![reference], Some(capabilities));
    Ok(PublicationCase {
        directory,
        plan,
        report,
    })
}

#[test]
fn should_publish_capabilities_when_every_evidence_reference_matches_output()
-> Result<(), Box<dyn Error>> {
    // Given: complete capability rows whose evidence references bind one exact output.
    let case = capability_publication(None)?;
    let mut evidence_source = Cursor::new(CAPABILITY_EVIDENCE_BYTES);

    // When: the typed capabilities result crosses publication with its retained evidence.
    let observed = publish_artifacts(
        &case.plan,
        &case.report,
        vec![ArtifactPublicationSource::new(
            "capability_evidence",
            &mut evidence_source,
        )],
    )?;

    // Then: capability evidence and canonical report are both committed exactly.
    assert_eq!(observed, ArtifactPublicationReceipt::Completed);
    assert_eq!(
        fs::read(case.directory.path().join("outputs/capability.json"))?,
        CAPABILITY_EVIDENCE_BYTES
    );
    assert_eq!(
        fs::read(case.directory.path().join("outputs/report.json"))?,
        serialize_report(&case.report)?
    );
    Ok(())
}

#[test]
fn should_refuse_capabilities_when_embedded_evidence_differs_from_output()
-> Result<(), Box<dyn Error>> {
    // Given: complete capability rows carrying a digest different from their report output.
    let foreign_digest = sha256_hex(b"different");
    let case = capability_publication(Some(&foreign_digest))?;
    let mut evidence_source = Cursor::new(CAPABILITY_EVIDENCE_BYTES);

    // When: runner binding traverses every predicate, topology, cache, and route reference.
    let observed = publish_artifacts(
        &case.plan,
        &case.report,
        vec![ArtifactPublicationSource::new(
            "capability_evidence",
            &mut evidence_source,
        )],
    );

    // Then: no output is staged from a capabilities report with split evidence identity.
    assert_code(&observed, ArtifactPublicationErrorCode::OutputSetMismatch);
    assert!(
        !case
            .directory
            .path()
            .join("outputs/capability.json")
            .exists()
    );
    assert!(!case.directory.path().join("outputs/report.json").exists());
    Ok(())
}

fn given_plan(
    directory: &TestDirectory,
    request: &kamerton_contracts::v1::EngineRequest,
) -> Result<ArtifactPublicationPlan, super::super::ArtifactPublicationError> {
    ArtifactPublicationPlan::resolve(
        directory.path().join("request.json"),
        directory.path().join("outputs/report.json"),
        REQUEST_SHA256,
        request,
    )
}

fn capability_output() -> kamerton_contracts::v1::OutputDeclaration {
    given_output(
        "capability_evidence",
        ENGINE_PROTOCOL_CONTRACT_ID,
        "application/json",
        "outputs/capability.json",
    )
}

fn assert_code<TValue>(
    observed: &Result<TValue, super::super::ArtifactPublicationError>,
    expected: ArtifactPublicationErrorCode,
) {
    assert_eq!(
        observed.as_ref().map(|_| ()).map_err(|error| error.code()),
        Err(expected)
    );
}
