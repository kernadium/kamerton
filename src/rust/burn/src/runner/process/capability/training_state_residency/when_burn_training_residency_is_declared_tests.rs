//! Host-only projection controls, never physical Burn support evidence.

use super::*;

#[test]
fn should_retain_the_compiled_routes_without_fabricating_device_evidence()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: independently enumerated backend/store pairs, not a device observation.
    let mut expected = Vec::new();
    if cfg!(feature = "rocm") {
        expected.push(("burn_rocm", "bf16"));
    }
    if cfg!(feature = "cpu") {
        expected.extend([("burn_flex", "bf16"), ("burn_flex", "fp32")]);
    }
    // When: the source/build declaration is encoded and decoded without a runtime query.
    let inventory = declared()?;
    // Then: the full route and separately substantiated source property survive strict projection.
    assert_eq!(inventory.rows().len(), expected.len());
    let mut actual = Vec::new();
    for row in inventory.rows() {
        actual.push((
            row.resolved_execution().backend_id(),
            row.resolved_execution().storage_dtype(),
        ));
        assert_eq!(
            row.resolved_execution().compute_dtype(),
            row.resolved_execution().storage_dtype()
        );
        assert_eq!(row.status(), TrainingStateResidencyStatus::Implemented);
    }
    actual.sort();
    expected.sort();
    assert_eq!(actual, expected);
    let routes: Vec<_> = inventory
        .rows()
        .iter()
        .map(|row| row.resolved_execution().clone())
        .collect();
    assert_eq!(
        TrainingStateResidencyInventory::decode(&inventory.to_protocol_json(), &routes)?,
        inventory
    );
    Ok(())
}
