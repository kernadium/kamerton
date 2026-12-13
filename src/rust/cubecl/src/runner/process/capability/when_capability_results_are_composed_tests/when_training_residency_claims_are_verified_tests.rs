//! Hardware-query bytes do not establish the separate source/build residency property.

use super::*;
use kamerton_contracts::v1::{
    TrainingStateResidencyInventory, TrainingStateResidencyRow, TrainingStateResidencyStatus,
};

#[cfg(feature = "hip")]
#[test]
fn should_refuse_a_source_inconsistent_residency_result_even_when_query_evidence_is_clean()
-> Result<(), Box<dyn Error>> {
    // Given: a real completed host query and its clean device, producer and fixture joins.
    let argv = producer_argv();
    let (evidence, artifact, valid, snapshot) = host_product(&argv)?;
    let routes = super::super::execution_resolution::admitted_executions();
    let forged = TrainingStateResidencyInventory::new(
        &routes,
        routes
            .iter()
            .cloned()
            .map(|route| {
                TrainingStateResidencyRow::new(route, TrainingStateResidencyStatus::NotStarted)
            })
            .collect(),
    )?;
    // When: only the exact offering/status property is dropped or substituted.
    for inventory in [TrainingStateResidencyInventory::new(&[], vec![])?, forged] {
        let changed = CapabilitiesResult::new(
            valid.dtype_denominator_id(),
            valid.selftest_fixture_roster_sha256(),
            valid.device_rows().to_vec(),
            valid.predicate_rows().to_vec(),
            inventory,
            &registry()?,
        )?;
        // Then: no hardware-query predicate can stand in for the engine-owned source declaration.
        assert!(!verify(
            &evidence,
            &artifact,
            &changed,
            CapabilityProducer {
                argv: &argv,
                sha256: PRODUCER_SHA256
            },
            &snapshot
        ));
    }
    Ok(())
}
