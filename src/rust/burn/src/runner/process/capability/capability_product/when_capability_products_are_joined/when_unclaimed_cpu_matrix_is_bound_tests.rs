//! Compile-target framing cannot turn absent CPU matrix proof into an evidenced negative.
use super::*;
use kamerton_contracts::v1::{
    CapabilityDeviceRow, CapabilityEvidenceReference, CapabilityEvidenceValues,
    CapabilityPredicateReference, CapabilityPredicateRow, DtypeCapabilityRow,
};

#[test]
fn should_reject_a_fabricated_compile_negative_when_cpu_matrix_proof_is_unclaimed()
-> Result<(), Box<dyn Error>> {
    // Given: an actual CPU product, whose native-matrix question has no resolving proof.
    let observation = crate::engine::query_capability_evidence_for_backend("burn_flex")?;
    let request = request_for_execution(
        crate::engine::when_cpu_graph_is_executed_tests::execution("bf16"),
    );
    let mut product = prepare(&observation, &request, &argv(), PRODUCER)?;
    verify(&product, &observation, &request, &argv(), PRODUCER)?;
    let registry = super::super::super::capability_registry::registry_for_backend("burn_flex")?;
    let mut predicates = product.result.predicate_rows().to_vec();
    let index = predicates
        .iter()
        .position(|row| {
            row.predicate_id()
                .ends_with(".bf16.native_matrix_core_on_this_device")
        })
        .ok_or("matrix row absent")?;
    let original = &predicates[index];
    assert!(original.evidence_reference().is_none());
    // When: a locally well-formed compile-target reference and false dtype field are forged together.
    let evidence = CapabilityEvidenceReference::compile_target(
        CapabilityEvidenceValues::from_artifact(
            &product.reference,
            &argv(),
            PRODUCER,
            format!("/predicates/{index}/predicate_value"),
        ),
        original.device_key().target_identity().clone(),
        CapabilityPredicateReference::new(original.predicate_id(), false, &registry)?,
    )?;
    predicates[index] = CapabilityPredicateRow::new(
        original.device_key().clone(),
        original.predicate_id(),
        false,
        evidence,
        &registry,
    )?;
    let device = &product.result.device_rows()[0];
    let mut dtypes = device.dtype_capabilities().to_vec();
    dtypes[0] = DtypeCapabilityRow::new(
        "bf16",
        dtypes[0].type_present(),
        dtypes[0].library_accelerated(),
        false,
    )?;
    let devices = vec![CapabilityDeviceRow::new(
        device.device_key().clone(),
        device.topology().clone(),
        dtypes,
        device.instruction_routes().to_vec(),
    )];
    product.result = CapabilitiesResult::new(
        product.result.dtype_denominator_id(),
        product.result.selftest_fixture_roster_sha256(),
        devices,
        predicates,
        product.result.training_state_residency().clone(),
        &registry,
    )?;
    // Then: producer/target/shape authentication does not supply the missing observed false.
    assert!(verify(&product, &observation, &request, &argv(), PRODUCER).is_err());
    Ok(())
}
