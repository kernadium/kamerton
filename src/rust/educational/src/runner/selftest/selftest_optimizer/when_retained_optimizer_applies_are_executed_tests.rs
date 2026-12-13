//! Actual sixteen optimizer applies with independent retained starts, not fabricated producer frames.
use super::super::super::canonical_comparison;
use super::*;
use kamerton_contracts::v1::canonicalize_protocol_json;
use kamerton_cryptography::sha256_hex;

#[test]
fn should_execute_all_sixteen_actual_applies_and_keep_the_complete_route_variant_step_closure()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: both rust_educational numeric routes and all independently retained optimizer starting states.
    let inventory = FixtureInventory::load()?;
    // When: existing complete state-load, native optimizer and checkpoint operations execute.
    let rows = execute(&inventory)?;
    // Then: each actual apply preserves its exact counter and complete four-member publication.
    require_complete(&rows)?;
    assert_eq!(rows.len(), 16);
    for row in rows {
        assert!(!row.members[0].is_empty());
        assert!(!row.members[2].is_empty());
    }
    Ok(())
}

#[test]
fn should_refuse_missing_apply_and_missing_publication_member_without_relaxing_the_closure()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a complete set of actual private optimizer observations.
    let inventory = FixtureInventory::load()?;
    let mut rows = execute(&inventory)?;
    // When: one apply is absent, then one required state member is empty.
    assert!(require_complete(&rows[..15]).is_err());
    rows[0].members[1].clear();
    // Then: no partial execution or state publication closure becomes success.
    assert!(require_complete(&rows).is_err());
    Ok(())
}

#[test]
fn should_join_every_actual_isolated_apply_without_claiming_public_optimizer_qualification()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: independently authenticated starts and gradients, not fabricated public reports.
    let inventory = FixtureInventory::load()?;
    for declaration in inventory.route_rows("optimizer_apply_kat")? {
        let input = json(inventory.bytes(text(field(&declaration, "input_sha256")?)?)?)?;
        let references = array(field(&input, "source_case_manifests")?)?;
        assert_eq!(references.len(), 2);
        // When: fresh owners repeat each retained isolated apply on this same rust_educational route.
        let observations = execute_row(&inventory, &declaration)?;
        let repeated = execute_row(&inventory, &declaration)?;
        for (observed, repeated) in observations.iter().zip(repeated) {
            assert_eq!(observed.mode, repeated.mode);
            assert_eq!(observed.variant, repeated.variant);
            assert_eq!(observed.apply_number, repeated.apply_number);
            assert_eq!(observed.members, repeated.members);
            let reference = match observed.variant {
                OptimizerVariant::AdamW32 => &references[0],
                OptimizerVariant::HybridBlockwiseAdamW8Bit => &references[1],
            };
            let result = canonical_comparison::compare_optimizer(
                reference,
                &observed.mode,
                observed.apply_number,
                &observed.members,
            )?;
            // Then: actual member digests/phase join the ONE judge; missing evidence stays explicit.
            canonical_comparison::require_optimizer_result(&result)?;
            assert_eq!(
                text(field(&result, "manifest_sha256")?)?,
                text(field(reference, "sha256")?)?
            );
            assert_eq!(
                text(field(&result, "phase")?)?,
                format!("apply{:02}", observed.apply_number)
            );
            let digests = array(field(&result, "observed_sha256")?)?;
            assert_eq!(digests.len(), observed.members.len());
            for (digest, member) in digests.iter().zip(&observed.members) {
                assert_eq!(text(digest)?, sha256_hex(member));
            }
            eprintln!(
                "RUST_EDUCATIONAL_INTERNAL_OPTIMIZER mode={} variant={:?} apply={} judgments={}",
                observed.mode,
                observed.variant,
                observed.apply_number,
                String::from_utf8(canonicalize_protocol_json(&result)?)?
            );
        }
    }
    Ok(())
}

#[test]
fn should_refuse_optimizer_member_identity_and_phase_substitution_before_numerical_judgment()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: one complete actual isolated apply and its authenticated manifest/state descriptor.
    let inventory = FixtureInventory::load()?;
    let declaration = inventory
        .route_rows("optimizer_apply_kat")?
        .pop()
        .ok_or("optimizer declaration absent")?;
    let input = json(inventory.bytes(text(field(&declaration, "input_sha256")?)?)?)?;
    let reference = &array(field(&input, "source_case_manifests")?)?[0];
    let observed = execute_row(&inventory, &declaration)?;
    let observed = observed.first().ok_or("optimizer observation absent")?;
    let original = observed.members.clone();
    let mut corrupted = original.clone();
    let byte = corrupted[2].last_mut().ok_or("state tensorpack empty")?;
    *byte ^= 1;
    let mut wrong_identity = original.clone();
    wrong_identity[1] = String::from_utf8(original[1].clone())?
        .replacen(&sha256_hex(&original[2]), &"0".repeat(64), 1)
        .into_bytes();
    let accepted = canonical_comparison::compare_optimizer(
        reference,
        &observed.mode,
        observed.apply_number,
        &observed.members,
    )?;
    canonical_comparison::require_optimizer_result(&accepted)?;
    // When: payload CRC, a descriptor-bound state SHA, or the closed phase disagrees.
    let mismatched = canonical_comparison::compare_optimizer(
        reference,
        &observed.mode,
        observed.apply_number,
        &corrupted,
    );
    let identity = canonical_comparison::compare_optimizer(
        reference,
        &observed.mode,
        observed.apply_number,
        &wrong_identity,
    );
    let wrong_phase =
        canonical_comparison::compare_optimizer(reference, &observed.mode, 0, &observed.members);
    // Then: the actual authentication/phase guards fire; even NoEvidence cannot hide corruption.
    assert!(mismatched.is_err_and(|error| {
        error.contains("TensorPackFormatError: payload CRC-32/ISO-HDLC mismatch")
    }));
    assert!(identity.is_err_and(|error| {
        error.contains("TensorPackFormatError: complete-file SHA-256 mismatch")
    }));
    assert!(wrong_phase.is_err_and(|error| {
        error.contains("CanonicalReferenceError: calibrated scope labels differ from manifest")
    }));
    assert_eq!(observed.members, original);
    Ok(())
}
