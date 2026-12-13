//! Complete-result fixtures keep device, dtype, roster and predicate joins independent.

use super::*;
use rstest::rstest;

fn second_device() -> Result<CapabilityDeviceKey, CapabilityContractError> {
    let original = device_key(ROUTE)?;
    CapabilityDeviceKey::new(
        original.engine_id(),
        original.backend_id(),
        original.provider_id(),
        "host_cpu_second",
        original.target_identity().clone(),
    )
}

fn two_device_result(
    registry: &CapabilityRegistry,
) -> Result<CapabilitiesResult, CapabilityContractError> {
    let valid = result(registry, ROUTE, None)?;
    let second = second_device()?;
    let first_row = &valid.device_rows()[0];
    let second_row = CapabilityDeviceRow::new(
        second.clone(),
        topology(&second)?,
        first_row.dtype_capabilities().to_vec(),
        vec![],
    );
    let mut predicates = valid.predicate_rows().to_vec();
    for original in valid.predicate_rows() {
        predicates.push(CapabilityPredicateRow::new(
            second.clone(),
            original.predicate_id(),
            original.predicate_value(),
            runtime_evidence(&second, original.predicate_id())?,
            registry,
        )?);
    }
    admit_rows(registry, vec![first_row.clone(), second_row], predicates)
}

#[test]
fn should_preserve_independent_device_rows_when_the_same_registry_serves_two_devices()
-> Result<(), Box<dyn Error>> {
    // Given: one registry describes two separately evidenced device instances.
    let registry = registry()?;
    // When: the complete production validator joins the canonical device and predicate rosters.
    let observed = two_device_result(&registry)?;
    // Then: each device owns three questions for both bf16/fp32, without borrowing peer evidence.
    assert_eq!(observed.device_rows().len(), 2);
    assert_eq!(observed.predicate_rows().len(), 12);
    for device in observed.device_rows() {
        assert_eq!(
            observed
                .predicate_rows()
                .iter()
                .filter(|row| row.device_key() == device.device_key())
                .count(),
            6
        );
    }
    Ok(())
}

#[rstest]
#[case::descending(false)]
#[case::duplicate(true)]
fn should_refuse_ambiguous_devices_when_complete_roster_order_is_broken(
    #[case] duplicate: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: an admitted two-device result, changed only in its device roster.
    let registry = registry()?;
    let valid = two_device_result(&registry)?;
    let mut devices = valid.device_rows().to_vec();
    if duplicate {
        devices[1] = devices[0].clone();
    } else {
        devices.reverse();
    }
    // When: the real complete-result constructor receives the ambiguous device keys.
    let observed = admit_rows(&registry, devices, valid.predicate_rows().to_vec());
    // Then: duplicates and descending keys are both refused before publication.
    assert_eq!(error_code(&observed), Some("noncanonical_device_order"));
    Ok(())
}

#[rstest]
#[case::descending(false)]
#[case::duplicate(true)]
fn should_refuse_ambiguous_predicates_when_complete_roster_order_is_broken(
    #[case] duplicate: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: an admitted result with only the ordered predicate roster changed.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;
    let mut predicates = valid.predicate_rows().to_vec();
    if duplicate {
        predicates[1] = predicates[0].clone();
    } else {
        predicates.swap(0, 1);
    }
    // When: complete-result admission sees a repeated or descending predicate identity.
    let observed = admit_rows(&registry, valid.device_rows().to_vec(), predicates);
    // Then: no predicate can shadow a second row with the same canonical key.
    assert_eq!(error_code(&observed), Some("noncanonical_predicate_order"));
    Ok(())
}

#[rstest]
#[case::missing(0)]
#[case::descending(1)]
#[case::duplicate(2)]
fn should_refuse_an_incomplete_dtype_roster_when_device_rows_are_joined(
    #[case] mutation: u8,
) -> Result<(), Box<dyn Error>> {
    // Given: a complete result with one device's diagnostic dtype roster corrupted.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;
    let device = &valid.device_rows()[0];
    let mut dtypes = device.dtype_capabilities().to_vec();
    match mutation {
        0 => {
            dtypes.pop();
        }
        1 => dtypes.swap(0, 1),
        _ => dtypes[1] = dtypes[0].clone(),
    }
    let changed = CapabilityDeviceRow::new(
        device.device_key().clone(),
        device.topology().clone(),
        dtypes,
        vec![],
    );
    // When: full admission matches dtype positions to the protocol denominator.
    let observed = admit_rows(&registry, vec![changed], valid.predicate_rows().to_vec());
    // Then: a missing, reordered or duplicated diagnostic dtype cannot pass.
    assert_eq!(error_code(&observed), Some("invalid_dtype_denominator"));
    Ok(())
}

#[test]
fn should_refuse_foreign_denominator_identity_when_other_rosters_are_complete()
-> Result<(), Box<dyn Error>> {
    // Given: otherwise valid records cannot redefine the governing dtype denominator.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;
    // When: the result constructor receives a foreign protocol identity.
    let observed = CapabilitiesResult::new(
        "kamerton:engine_protocol:2.0",
        ZERO_SHA,
        valid.device_rows().to_vec(),
        valid.predicate_rows().to_vec(),
        valid.training_state_residency().clone(),
        &registry,
    );
    // Then: neither complete rows nor a canonical roster digest can authorize that identity.
    assert_eq!(error_code(&observed), Some("invalid_dtype_denominator_id"));
    Ok(())
}

#[test]
fn should_refuse_borrowed_predicates_when_a_second_device_lacks_its_own_row()
-> Result<(), Box<dyn Error>> {
    // Given: the first device has a false predicate that is absent only for its peer.
    let registry = registry()?;
    let valid = two_device_result(&registry)?;
    let missing = format!("{ROUTE}.bf16.type_present");
    let second = second_device()?;
    let predicates = valid
        .predicate_rows()
        .iter()
        .filter(|row| !(row.device_key() == &second && row.predicate_id() == missing))
        .cloned()
        .collect();
    // When: complete admission resolves the registered predicate on each exact device.
    let observed = admit_rows(&registry, valid.device_rows().to_vec(), predicates);
    // Then: an identically named first-device predicate cannot fill the missing peer row.
    assert_eq!(error_code(&observed), Some("required_predicate_missing"));
    Ok(())
}

#[test]
fn should_refuse_orphan_predicates_when_their_exact_device_is_not_declared()
-> Result<(), Box<dyn Error>> {
    // Given: a locally well-formed predicate names a device absent from the result.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;
    let orphan = second_device()?;
    let mut predicates = valid.predicate_rows().to_vec();
    let original = predicates.remove(0);
    predicates.push(CapabilityPredicateRow::new(
        orphan.clone(),
        original.predicate_id(),
        original.predicate_value(),
        runtime_evidence(&orphan, "query")?,
        &registry,
    )?);
    // When: the complete validator joins the canonical predicate list to device rows.
    let observed = admit_rows(&registry, valid.device_rows().to_vec(), predicates);
    // Then: a new device identity cannot be introduced by evidence alone.
    assert_eq!(error_code(&observed), Some("predicate_device_missing"));
    Ok(())
}

#[test]
fn should_refuse_foreign_provider_registration_when_a_predicate_names_another_route()
-> Result<(), Box<dyn Error>> {
    // Given: a foreign device cannot borrow a locally registered predicate identity.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;
    let foreign = device_key("rust_foreign.cpu_scalar.project_owned_scalar")?;
    let device = CapabilityDeviceRow::new(
        foreign.clone(),
        topology(&foreign)?,
        valid.device_rows()[0].dtype_capabilities().to_vec(),
        vec![],
    );
    let original = &valid.predicate_rows()[0];
    let predicate = CapabilityPredicateRow::new(
        foreign.clone(),
        original.predicate_id(),
        original.predicate_value(),
        runtime_evidence(&foreign, "query")?,
        &registry,
    )?;
    // When: result admission checks the provider route before using the predicate value.
    let observed = admit_rows(&registry, vec![device], vec![predicate]);
    // Then: registry membership does not authorize a different engine/provider route.
    assert_eq!(
        error_code(&observed),
        Some("predicate_provider_route_mismatch")
    );
    Ok(())
}
