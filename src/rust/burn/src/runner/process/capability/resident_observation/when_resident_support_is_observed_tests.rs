//! Actual present-route cycles and a separate evidence-binding negative control.

use super::*;

#[test]
fn should_advertise_only_executed_routes_when_resident_support_is_observed()
-> Result<(), Box<dyn Error>> {
    // Given: the executable's real compiled route inventory and fresh execution witnesses.
    EXECUTION_WITNESSES.with(|witnesses| witnesses.borrow_mut().clear());
    // When: every compiled and present route executes two distinct-input cycles.
    let observed = observe()?;
    // Then: absent devices alone may remain not_started; every implemented row has real work.
    assert_eq!(
        observed.rows().len(),
        super::super::execution::offerings().len()
    );
    for row in observed.rows() {
        if row.resolved_execution().backend_id() == "burn_flex" {
            assert_eq!(row.status(), TrainingStateResidencyStatus::Implemented);
        }
    }
    // Two blocks have eight real products; each successful route executes all four forwards.
    let actual_products = EXECUTION_WITNESSES.with(|witnesses| {
        witnesses
            .borrow()
            .iter()
            .map(|witness| witness())
            .collect::<Vec<_>>()
    });
    assert_eq!(
        actual_products,
        vec![
            32;
            observed
                .rows()
                .iter()
                .filter(|row| row.status() == TrainingStateResidencyStatus::Implemented)
                .count()
        ]
    );
    Ok(())
}

#[test]
fn should_reject_unbound_advertisements_when_the_capability_product_is_verified()
-> Result<(), Box<dyn Error>> {
    // Given: a real observation/product whose advertisement is then independently corrupted.
    let mut observation = crate::engine::query_capability_evidence_for_backend("burn_flex")?;
    let observed = observe()?;
    observation.resident_forward_sequence = Some(observed);
    let request = request();
    let argv = ["kamerton-engine-rust_burn".into(), "capabilities".into()];
    let producer = "1".repeat(64);
    let mut product =
        super::super::capability_product::prepare(&observation, &request, &argv, &producer)?;
    product.result = product.result.clone().with_resident_forward_sequence(
        TrainingStateResidencyInventory::new(
            &super::super::execution::offerings(),
            super::super::execution::offerings()
                .into_iter()
                .map(|route| {
                    TrainingStateResidencyRow::new(route, TrainingStateResidencyStatus::NotStarted)
                })
                .collect(),
        )?,
    )?;
    // When: the actual capability product verifier joins the changed advertisement to evidence.
    let verified = super::super::capability_product::verify(
        &product,
        &observation,
        &request,
        &argv,
        &producer,
    );
    // Then: the mutation cannot be published as observed support.
    assert!(verified.is_err());
    Ok(())
}

fn request() -> kamerton_contracts::v1::EngineRequest {
    use kamerton_contracts::v1::{
        ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues, OutputDeclaration,
    };
    EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "resident-host-control".into(),
        verb: "capabilities".into(),
        output_directory: "out".into(),
        requested_execution: super::super::execution::admitted_cpu_execution("bf16"),
        allow_substitution: false,
        configuration: object(vec![]),
        inputs: Box::new([]),
        expected_outputs: vec![OutputDeclaration::new(
            "capability_evidence".into(),
            ENGINE_PROTOCOL_CONTRACT_ID.into(),
            "application/json".into(),
            "out/evidence.json".into(),
        )]
        .into(),
    })
}
