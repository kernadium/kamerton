//! Unclaimed matrix answers cannot acquire fabricated false evidence or another disclosure.
use super::*;

#[rstest]
#[case::library("library_accelerated")]
#[case::matrix("native_matrix_core_on_this_device")]
fn should_reject_false_coercion_when_the_exact_dtype_proof_is_missing(
    #[case] kind: &str,
) -> TestResult {
    // Given: the actual production product, including a resolving type-present answer.
    let product = given_product()?;
    assert!(verify_evidence(
        &product.evidence_bytes,
        &product.evidence_reference,
        &product.result
    ));
    let original = String::from_utf8(product.evidence_bytes.clone())?;
    // When: an unclaimed answer is rewritten to a false and the envelope is genuinely rebound.
    let changed = original.replacen(
        &format!("\"{kind}\":\"not_claimed\""),
        &format!("\"{kind}\":false"),
        1,
    );
    assert_ne!(original, changed);
    let (artifact, result) = reauthenticate(&product, changed.as_bytes())?;
    // Then: byte authentication cannot invent the unavailable matrix/non-use proof.
    assert!(!verify_evidence(changed.as_bytes(), &artifact, &result));
    Ok(())
}

#[rstest]
#[case::library("library_accelerated")]
#[case::matrix("native_matrix_core_on_this_device")]
fn should_reject_another_disclosure_when_the_unknown_row_is_source_bound(
    #[case] kind: &str,
) -> TestResult {
    // Given: a complete valid source-bound product and its exact unknown predicate.
    let product = given_product()?;
    let registry = capability_result::registry()?;
    let mut rows = product.result.predicate_rows().to_vec();
    let index = rows
        .iter()
        .position(|row| row.predicate_id().ends_with(&format!(".bf16.{kind}")))
        .ok_or("unknown row absent")?;
    assert!(rows[index].evidence_reference().is_none());
    // When: the typed result keeps not_claimed but substitutes a different nonblank disclosure.
    rows[index] = CapabilityPredicateRow::not_claimed(
        rows[index].device_key().clone(),
        rows[index].predicate_id(),
        "planted unrelated missing proof",
        &registry,
    )?;
    let result = CapabilitiesResult::new(
        product.result.dtype_denominator_id(),
        product.result.selftest_fixture_roster_sha256(),
        product.result.device_rows().to_vec(),
        rows,
        product.result.training_state_residency().clone(),
        &registry,
    )?;
    // Then: only the actual source-owned missing proof is accepted, never a generic unknown slot.
    assert!(!verify_evidence(
        &product.evidence_bytes,
        &product.evidence_reference,
        &result
    ));
    Ok(())
}
