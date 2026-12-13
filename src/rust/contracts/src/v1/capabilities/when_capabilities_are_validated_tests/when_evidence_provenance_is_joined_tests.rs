//! Evidence must resolve the exact device, registered class and compile predicate.

use super::*;
use rstest::rstest;

const COMPILE_KIND: &str = "source_compile_fact";

fn extended_registry(
    kind: &str,
    classification: &str,
) -> Result<CapabilityRegistry, CapabilityContractError> {
    let mut registrations = registry()?.registrations().to_vec();
    registrations.push(CapabilityPredicateRegistration::new(
        CapabilityPredicateRegistrationValues {
            provider_route_id: ROUTE.into(),
            dtype: None,
            predicate_kind: kind.into(),
            predicate_id: format!("{ROUTE}.{kind}").into_boxed_str(),
            evaluation_classification: classification.into(),
            unsupported_reason_code: "fact_unavailable".into(),
        },
    )?);
    CapabilityRegistry::new(registrations)
}

fn append_predicate(
    registry: &CapabilityRegistry,
    valid: &CapabilitiesResult,
    predicate: CapabilityPredicateRow,
) -> Result<CapabilitiesResult, CapabilityContractError> {
    let mut predicates = valid.predicate_rows().to_vec();
    predicates.push(predicate);
    predicates.sort_by(|left, right| left.predicate_id().cmp(right.predicate_id()));
    admit_rows(registry, valid.device_rows().to_vec(), predicates)
}

fn compile_candidate(
    target: TargetIdentity,
    reference_id: &str,
    reference_value: bool,
) -> Result<CapabilitiesResult, CapabilityContractError> {
    let registry = extended_registry(COMPILE_KIND, "compile_target")?;
    let valid = result(&super::registry()?, ROUTE, None)?;
    let device = valid.device_rows()[0].device_key();
    let evidence = CapabilityEvidenceReference::compile_target(
        evidence_values(),
        target,
        CapabilityPredicateReference::new(reference_id, reference_value, &registry)?,
    )?;
    let predicate = CapabilityPredicateRow::new(
        device.clone(),
        format!("{ROUTE}.{COMPILE_KIND}"),
        true,
        evidence,
        &registry,
    )?;
    append_predicate(&registry, &valid, predicate)
}

#[test]
fn should_bind_compile_evidence_when_target_and_own_predicate_resolve_exactly()
-> Result<(), Box<dyn Error>> {
    // Given: compile evidence refers to its own true row and the exact device target.
    let target = device_key(ROUTE)?.target_identity().clone();
    let identity = format!("{ROUTE}.{COMPILE_KIND}");
    // When: the complete validator resolves that compile-target reference.
    let observed = compile_candidate(target.clone(), &identity, true)?;
    // Then: the accepted reference retains both its target and exact predicate identity.
    let row = observed
        .predicate_rows()
        .iter()
        .find(|row| row.predicate_id() == identity)
        .ok_or("compiled predicate absent")?;
    let reference = row.evidence_reference().ok_or("proven evidence absent")?;
    assert_eq!(reference.target_identity(), Some(&target));
    assert_eq!(
        reference
            .capability_predicate()
            .ok_or("compile reference absent")?
            .predicate_id(),
        identity
    );
    Ok(())
}

#[rstest]
#[case::target_value("rust_target_triple", "other-target")]
#[case::target_scheme("other_target_scheme", "x86_64-unknown-linux-gnu")]
fn should_refuse_compile_evidence_when_target_identity_differs(
    #[case] scheme: &str,
    #[case] value: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: well-formed compile evidence names a different target value or scheme.
    let identity = format!("{ROUTE}.{COMPILE_KIND}");
    let target = TargetIdentity::new(scheme, value)?;
    // When: complete-result admission compares the evidence to its exact device target.
    let observed = compile_candidate(target, &identity, true);
    // Then: another target cannot inherit this device's compiled capability.
    assert_eq!(
        error_code(&observed),
        Some("compile_evidence_target_mismatch")
    );
    Ok(())
}

#[rstest]
#[case::disagrees_with_own_value(true)]
#[case::borrows_a_different_true_row(false)]
fn should_refuse_compile_evidence_when_its_predicate_binding_is_crossed(
    #[case] own_row: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: either an inverted own-row reference or a different true runtime predicate.
    let suffix = if own_row {
        COMPILE_KIND
    } else {
        "fp32.type_present"
    };
    let identity = format!("{ROUTE}.{suffix}");
    let target = device_key(ROUTE)?.target_identity().clone();
    // When: the production join resolves both identity and value, not merely any true predicate.
    let observed = compile_candidate(target, &identity, !own_row);
    // Then: neither a crossed Boolean nor a borrowed row authenticates the compile claim.
    assert_eq!(
        error_code(&observed),
        Some("compile_evidence_predicate_mismatch")
    );
    Ok(())
}

#[test]
fn should_refuse_runtime_evidence_when_its_executed_device_is_a_peer() -> Result<(), Box<dyn Error>>
{
    // Given: a declared device row carries locally valid evidence from a different device.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;
    let device = valid.device_rows()[0].device_key();
    let peer = CapabilityDeviceKey::new(
        device.engine_id(),
        device.backend_id(),
        device.provider_id(),
        "host_cpu_peer",
        device.target_identity().clone(),
    )?;
    let original = &valid.predicate_rows()[0];
    let mut predicates = valid.predicate_rows().to_vec();
    predicates[0] = CapabilityPredicateRow::new(
        device.clone(),
        original.predicate_id(),
        original.predicate_value(),
        runtime_evidence(&peer, "query")?,
        &registry,
    )?;
    // When: the complete result validates the evidence's executed-device binding.
    let observed = admit_rows(&registry, valid.device_rows().to_vec(), predicates);
    // Then: a same-provider peer is still a distinct execution authority.
    assert_eq!(
        error_code(&observed),
        Some("runtime_evidence_device_mismatch")
    );
    Ok(())
}

#[test]
fn should_refuse_changed_provenance_class_when_predicate_registration_requires_runtime()
-> Result<(), Box<dyn Error>> {
    // Given: a registered runtime-query predicate is replaced by valid measured metadata.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;
    let original = &valid.predicate_rows()[0];
    let evidence = CapabilityEvidenceReference::measured_for_named_target(
        evidence_values(),
        "named-target",
        "measurement",
        "contract-tests",
        "2026-12-31T23:59:59Z",
        "debt-entry",
    )?;
    let mut predicates = valid.predicate_rows().to_vec();
    predicates[0] = CapabilityPredicateRow::new(
        original.device_key().clone(),
        original.predicate_id(),
        original.predicate_value(),
        evidence,
        &registry,
    )?;
    // When: full admission joins the immutable registry's evidence classification.
    let observed = admit_rows(&registry, valid.device_rows().to_vec(), predicates);
    // Then: measured metadata cannot replace a required actual runtime query.
    assert_eq!(
        error_code(&observed),
        Some("predicate_evidence_class_mismatch")
    );
    Ok(())
}

#[rstest]
#[case::authenticated_query(ZERO_SHA, None)]
#[case::unbound_query("query", Some("invalid_sha256"))]
fn should_require_query_identity_when_strict_scalar_semantics_are_reported(
    #[case] query_id: &str,
    #[case] expected_error: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: the provider-wide strict-scalar predicate requires an authenticated query identity.
    let kind = "execution_environment_strict_scalar_semantics";
    let registry = extended_registry(kind, "runtime_query")?;
    let valid = result(&super::registry()?, ROUTE, None)?;
    let device = valid.device_rows()[0].device_key();
    let predicate = CapabilityPredicateRow::new(
        device.clone(),
        format!("{ROUTE}.{kind}"),
        true,
        runtime_evidence(device, query_id)?,
        &registry,
    )?;
    // When: complete validation applies the query binding beyond generic nonempty text.
    let observed = append_predicate(&registry, &valid, predicate);
    // Then: a canonical query digest passes and an unbound label is rejected.
    assert_eq!(error_code(&observed), expected_error);
    Ok(())
}

#[rstest]
#[case::same_device_false("bf16", None)]
#[case::resolved_true("fp32", Some("not_applicable_predicate_true"))]
fn should_resolve_not_applicable_facts_when_a_false_reference_names_a_real_predicate(
    #[case] dtype: &str,
    #[case] expected_error: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: the DTO's false reference is not proof of the actual registered predicate value.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;
    let device = &valid.device_rows()[0];
    let reference = CapabilityPredicateReference::new(
        format!("{ROUTE}.{dtype}.type_present"),
        false,
        &registry,
    )?;
    let topology = CapabilityTopology::new(
        device.topology().compute_unit_count().clone(),
        CapabilityFactSlot::not_applicable("dtype_not_present", reference, &registry)?,
        device.topology().cache_hierarchy().clone(),
        device.topology().shared_memory_size().clone(),
    )?;
    let changed = CapabilityDeviceRow::new(
        device.device_key().clone(),
        topology,
        device.dtype_capabilities().to_vec(),
        vec![],
    );
    // When: whole-result validation resolves the fact on the exact device rather than trusting the DTO.
    let observed = admit_rows(&registry, vec![changed], valid.predicate_rows().to_vec());
    // Then: the same-device false row passes but an actually true row cannot excuse a missing fact.
    assert_eq!(error_code(&observed), expected_error);
    Ok(())
}
