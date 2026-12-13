//! Mutation-focused tests for the final capability-evidence verification join.

use kamerton_contracts::v1::{
    ArtifactReference, CapabilitiesResult, CapabilityDeviceKey, CapabilityEvidenceReference,
    CapabilityPredicateReference, CapabilityPredicateRow, TargetIdentity,
};
use rstest::rstest;

use super::{
    capability_evidence_test_support::{
        PRODUCER_SHA256, TestResult, evidence_values, given_product, reauthenticate, replace_first,
        require_ok, require_some, verify_evidence,
    },
    capability_evidence_verification::predicate_provenance_matches,
    capability_result::{self, CapabilityProduct},
};

const STRICT_PREDICATE_ID: &str = "rust_educational.cpu_scalar.project_owned_scalar.execution_environment_strict_scalar_semantics";
const SHARED_MEMORY_PREDICATE_ID: &str =
    "rust_educational.cpu_scalar.project_owned_scalar.software_managed_shared_memory_route_present";
const VECTOR_PREDICATE_ID: &str =
    "rust_educational.cpu_scalar.project_owned_scalar.vector_instruction_route_present";

mod when_training_residency_claims_are_verified_tests;
mod when_unproved_dtype_answers_are_verified_tests;

#[test]
fn should_accept_evidence_when_complete_retained_identity_is_clean() -> TestResult {
    // Given: production-composed evidence, output identity, result rows, and producer identity.
    let product = given_product()?;

    // When: the final verifier independently rejoins every retained fact.
    let accepted = verify_evidence(
        &product.evidence_bytes,
        &product.evidence_reference,
        &product.result,
    );

    // Then: the clean canonical product is accepted.
    assert!(accepted);
    Ok(())
}

#[test]
fn should_report_compiler_selected_target_when_capabilities_are_constructed() -> TestResult {
    // Given: Cargo forwarded its compiler-selected target into this package at build time.
    let product = given_product()?;

    // When: the runtime capability result exposes its closed target identity.
    let target = product.result.device_rows()[0]
        .device_key()
        .target_identity();

    // Then: the runtime value is the exact build-script-forwarded target, without inference.
    assert_eq!(target.scheme(), "rust_target_triple");
    assert_eq!(target.value(), env!("KAMERTON_RUST_TARGET_TRIPLE"));
    Ok(())
}

#[test]
fn should_reject_evidence_when_canonical_bytes_are_tampered() -> TestResult {
    // Given: parseable evidence with re-authenticated extent and digest but noncanonical spacing.
    let product = given_product()?;
    let mut altered = product.evidence_bytes.clone();
    altered.insert(0, b' ');
    let (artifact, result) = reauthenticate(&product, &altered)?;

    // When: the final verifier compares retained bytes with their canonical projection.
    let accepted = verify_evidence(&altered, &artifact, &result);

    // Then: re-authentication cannot make a noncanonical representation acceptable.
    assert!(!accepted);
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum ArtifactMutation {
    Path,
    MediaType,
    ByteCount,
    Sha256,
}

#[rstest]
#[case::path(ArtifactMutation::Path)]
#[case::media_type(ArtifactMutation::MediaType)]
#[case::byte_count(ArtifactMutation::ByteCount)]
#[case::sha256(ArtifactMutation::Sha256)]
fn should_reject_evidence_when_artifact_identity_is_tampered(
    #[case] mutation: ArtifactMutation,
) -> TestResult {
    // Given: clean evidence and result rows with one adjacent output-reference mutation.
    let product = given_product()?;
    let artifact = mutate_artifact(&product.evidence_reference, mutation);

    // When: the final verifier binds bytes and embedded references to that output identity.
    let accepted = verify_evidence(&product.evidence_bytes, &artifact, &product.result);

    // Then: no path, media type, extent, or digest mutation is accepted.
    assert!(!accepted);
    Ok(())
}

#[rstest]
#[case::strict_predicate(STRICT_PREDICATE_ID, "foreign.strict_predicate")]
#[case::device_key("\"device_id\":\"host_cpu\"", "\"device_id\":\"foreign_cpu\"")]
#[case::dtype_row("\"dtype\":\"bf16\"", "\"dtype\":\"fp16\"")]
#[case::provider_row(SHARED_MEMORY_PREDICATE_ID, "foreign.provider_predicate")]
#[case::topology_fact("\"fact_id\":\"compute_unit_count\"", "\"fact_id\":\"wave_width\"")]
#[case::topology_reason(
    "\"reason_code\":\"runtime_query_not_exposed\"",
    "\"reason_code\":\"foreign_reason\""
)]
#[case::predicate_value("\"predicate_value\":true", "\"predicate_value\":false")]
#[case::topology_value("\"query_result\":\"not_exposed\"", "\"query_result\":\"reported\"")]
#[case::producer_identity(
    PRODUCER_SHA256,
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
)]
fn should_reject_evidence_when_containing_identity_is_tampered(
    #[case] before: &str,
    #[case] after: &str,
) -> TestResult {
    // Given: one semantic evidence mutation with a newly correct artifact extent and digest.
    let product = given_product()?;
    let altered = replace_first(&product.evidence_bytes, before, after)?;
    let (artifact, result) = reauthenticate(&product, &altered)?;

    // When: the final verifier rejoins the evidence schema to unchanged assessed facts.
    let accepted = verify_evidence(&altered, &artifact, &result);

    // Then: a same-shaped, re-authenticated foreign identity remains a refusal.
    assert!(!accepted);
    Ok(())
}

#[test]
fn should_reject_evidence_when_pointer_targets_same_valued_registered_fact() -> TestResult {
    // Given: a true dtype predicate relabeled with another true predicate's valid pointer.
    let product = given_product()?;
    let result = swap_same_valued_pointer(&product)?;

    // When: value equality is checked together with the registration-owned pointer.
    let accepted = verify_evidence(
        &product.evidence_bytes,
        &product.evidence_reference,
        &result,
    );

    // Then: an adjacent same-valued fact cannot satisfy the registered row.
    assert!(!accepted);
    Ok(())
}

mod when_proven_reference_is_mutated_tests;

#[derive(Clone, Copy, Debug)]
enum CompileProvenanceMutation {
    Target,
    Predicate,
}

#[rstest]
#[case::target(CompileProvenanceMutation::Target)]
#[case::predicate(CompileProvenanceMutation::Predicate)]
fn should_reject_compile_provenance_when_target_or_predicate_is_foreign(
    #[case] mutation: CompileProvenanceMutation,
) -> TestResult {
    // Given: a compile-target reference with one valid but foreign provenance identity.
    let product = given_product()?;
    let registry = require_ok(capability_result::registry(), "production registry")?;
    let row = require_some(
        product
            .result
            .predicate_rows()
            .iter()
            .find(|row| row.predicate_id() == VECTOR_PREDICATE_ID),
        "compile-target predicate",
    )?;
    let reference = row.evidence_reference().ok_or("proven evidence absent")?;
    let target = match mutation {
        CompileProvenanceMutation::Target => require_ok(
            TargetIdentity::new("rust_target_triple", "foreign-target"),
            "foreign target mutation",
        )?,
        CompileProvenanceMutation::Predicate => row.device_key().target_identity().clone(),
    };
    let predicate = match mutation {
        CompileProvenanceMutation::Target => require_some(
            reference.capability_predicate(),
            "compile predicate identity",
        )?
        .clone(),
        CompileProvenanceMutation::Predicate => require_ok(
            CapabilityPredicateReference::new(SHARED_MEMORY_PREDICATE_ID, false, &registry),
            "foreign predicate mutation",
        )?,
    };
    let altered = require_ok(
        CapabilityEvidenceReference::compile_target(
            evidence_values(reference, reference.evidence_json_pointer()),
            target,
            predicate,
        ),
        "compile provenance mutation",
    )?;
    let registration = require_ok(registry.require(row.predicate_id()), "compile registration")?;

    // When: the provenance join is independently replayed against the result row.
    let accepted = predicate_provenance_matches(&altered, row, registration, None);

    // Then: neither another target nor another registered predicate can substitute.
    assert!(!accepted);
    Ok(())
}

fn mutate_artifact(reference: &ArtifactReference, mutation: ArtifactMutation) -> ArtifactReference {
    ArtifactReference::new(
        reference.name().into(),
        reference.contract_id().into(),
        match mutation {
            ArtifactMutation::MediaType => "application/octet-stream",
            _ => reference.media_type(),
        }
        .into(),
        match mutation {
            ArtifactMutation::Path => "outputs/foreign.json",
            _ => reference.path(),
        }
        .into(),
        match mutation {
            ArtifactMutation::ByteCount => "1",
            _ => reference.byte_count(),
        }
        .into(),
        match mutation {
            ArtifactMutation::Sha256 => {
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
            }
            _ => reference.sha256(),
        }
        .into(),
    )
}

fn swap_same_valued_pointer(product: &CapabilityProduct) -> TestResult<CapabilitiesResult> {
    let registry = require_ok(capability_result::registry(), "production registry")?;
    let mut rows = product.result.predicate_rows().to_vec();
    let source_index = require_some(
        rows.iter()
            .position(|row| row.predicate_id().ends_with(".bf16.type_present")),
        "source predicate",
    )?;
    let target = require_some(
        rows.iter()
            .find(|row| row.predicate_id().ends_with(".fp32.type_present")),
        "same-valued target predicate",
    )?;
    assert_eq!(
        rows[source_index].predicate_value().proven_value(),
        Some(true)
    );
    assert_eq!(target.predicate_value().proven_value(), Some(true));
    let source = &rows[source_index];
    let reference = source
        .evidence_reference()
        .ok_or("proven evidence absent")?;
    let altered = require_ok(
        CapabilityEvidenceReference::runtime_query(
            evidence_values(
                reference,
                target
                    .evidence_reference()
                    .ok_or("proven evidence absent")?
                    .evidence_json_pointer(),
            ),
            require_some(reference.query_id(), "runtime query identity")?,
            require_some(
                reference.executed_device_identity(),
                "runtime device identity",
            )?
            .clone(),
        ),
        "predicate pointer mutation",
    )?;
    rows[source_index] = require_ok(
        CapabilityPredicateRow::new(
            source.device_key().clone(),
            source.predicate_id(),
            source.predicate_value(),
            altered,
            &registry,
        ),
        "adjacent predicate row",
    )?;
    Ok(require_ok(
        CapabilitiesResult::new(
            product.result.dtype_denominator_id(),
            product.result.selftest_fixture_roster_sha256(),
            product.result.device_rows().to_vec(),
            rows,
            super::training_state_residency::declared()?,
            &registry,
        ),
        "same-valued pointer result",
    )?)
}
