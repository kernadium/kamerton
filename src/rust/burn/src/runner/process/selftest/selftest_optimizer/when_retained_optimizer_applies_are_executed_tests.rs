//! Retained source admission is host-only; actual eight-apply control requires the native slot.

use super::*;

#[test]
fn should_authenticate_all_eight_source_sets_before_native_execution()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the exact admitted Burn roster and independently retained case sources.
    let inventory = FixtureInventory::load()?;
    admit_sources(&inventory)?;
    let row = inventory.route_row("optimizer_apply_kat")?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let references = array(field(&input, "source_case_manifests")?)?;
    assert_eq!(references.len(), 2);
    // When: both actual variants and every complete apply source set are authenticated on host.
    for (reference, variant) in references.iter().zip([
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ]) {
        let manifest = json(inventory.reference_bytes(reference)?)?;
        let configuration = selftest_case::configuration(&inventory, &manifest)?;
        assert_eq!(
            configuration
                .optimizer_configuration()
                .ok_or("optimizer absent")?
                .optimizer_variant(),
            variant
        );
        for apply_number in 1..=4 {
            let sources = ApplySources::load(&inventory, &manifest, apply_number)?;
            let expected = expected_members(&inventory, &manifest, apply_number)?;
            selftest_case::require_inventory(&expected[0], &sources.parameters.bytes)?;
            selftest_case::require_inventory(&expected[2], &sources.tensorpack.bytes)?;
            selftest_case::batch_identity(&inventory, &manifest)?;
            let descriptor = decode_optimizer_state_artifact(
                &sources.descriptor.bytes,
                sources.descriptor.bytes.len() as u64,
                sources.descriptor.reference.sha256(),
            )?;
            // Then: all six exact members and source generations exist; no GPU result is inferred.
            assert!(
                BurnParameterGenerationId::parse(descriptor.parameter_generation_id()).is_some()
            );
            assert!(sources.parameters.bytes.len() > 1);
            assert!(sources.tensorpack.bytes.len() > 1);
            assert!(sources.ledger.bytes.len() > 1);
            assert!(sources.gradients.bytes.len() > 1);
            assert!(sources.freeze.bytes.len() > 1);
        }
    }
    Ok(())
}

#[test]
fn should_refuse_absent_roles_and_incomplete_observation_closures()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: actual retained input metadata and no fabricated native observation.
    let inventory = FixtureInventory::load()?;
    let row = inventory.route_row("optimizer_apply_kat")?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let reference = array(field(&input, "source_case_manifests")?)?
        .first()
        .ok_or("source absent")?;
    let manifest = json(inventory.reference_bytes(reference)?)?;
    // When: an absent source role and empty native observation closure are requested.
    assert!(artifact(&manifest, "unretained_role").is_err());
    // Then: neither missing retained bytes nor missing native work can become complete output.
    assert!(require_complete(&[]).is_err());
    Ok(())
}

#[test]
fn should_execute_eight_retained_optimizer_applies_without_reconstructing_a_producer_report()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: exact independently retained sources, not an invented ordinary producer report.
    let inventory = FixtureInventory::load()?;
    super::super::ordinary_capability::require_backend(inventory.execution.backend_id(), false)
        .map_err(|(_, message)| message)?;
    // When: the actual native load, imported-gradient update and checkpoint paths execute.
    let rows = execute(&inventory)?;
    // Then: eight ordered complete observations exist with actual before/after counts checked.
    require_complete(&rows)?;
    assert_eq!(rows.len(), 8);
    assert_eq!(rows[0].variant, OptimizerVariant::AdamW32);
    assert_eq!(rows[7].variant, OptimizerVariant::HybridBlockwiseAdamW8Bit);
    assert_eq!(rows[7].apply_number, 4);
    Ok(())
}

#[test]
fn should_authenticate_external_optimizer_ingress_without_qualifying_fixture_bytes()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: both retained variants and the four complete expected state checkpoints per variant.
    let inventory = FixtureInventory::load()?;
    let row = inventory.route_row("optimizer_apply_kat")?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let references = array(field(&input, "source_case_manifests")?)?;
    assert_eq!(references.len(), 2);
    for (reference_index, reference) in references.iter().enumerate() {
        let manifest = json(inventory.reference_bytes(reference)?)?;
        for index in 1..=4 {
            let members = expected_members(&inventory, &manifest, index)?;
            // When: unchanged independent fixture bytes enter the existing canonical judge.
            let judgment = crate::test_support::canonical_comparison::compare_optimizer(
                reference,
                inventory.execution.compute_dtype(),
                index,
                &members,
            )?;
            crate::test_support::canonical_comparison::require_optimizer_result(&judgment)?;
            assert_eq!(
                text(field(&judgment, "manifest_sha256")?)?,
                text(field(reference, "sha256")?)?
            );
            let status = text(field(field(&judgment, "result")?, "status")?)?;
            // Then: transport preserves each typed outcome; calibrated applies pass while
            // uncalibrated adamw32 apply04 stays explicit no_evidence.
            let expected_status = if reference_index == 0 && index == 4 {
                "no_evidence"
            } else {
                "pass"
            };
            assert_eq!(status, expected_status);
            eprintln!(
                "BURN_EXTERNAL_TOLERANCE_OPTIMIZER_FIXTURE {}",
                String::from_utf8(kamerton_contracts::v1::canonicalize_protocol_json(
                    &judgment
                )?)?
            );
        }
        let mut substituted = expected_members(&inventory, &manifest, 1)?;
        *substituted[2]
            .first_mut()
            .ok_or("optimizer component is empty")? ^= 1;
        assert!(
            crate::test_support::canonical_comparison::compare_optimizer(
                reference,
                inventory.execution.compute_dtype(),
                1,
                &substituted,
            )
            .is_err()
        );
    }
    Ok(())
}
