//! Host-only saved history controls; these checks never replay a reset or bind a device.

use super::require_reset_lineage;
use kamerton_configuration::{AdmittedConfiguration, InitializationRecord, OptimizerVariant};
use kamerton_contracts::v1::{
    NeuronResetGenerationEntry, NeuronResetGenerationLedger, OptimizerResetCoordinate,
    OptimizerResetEvent, OptimizerResetEventSlice, OptimizerResetEventValues,
    OptimizerResetSelection, encode_neuron_reset_generation_ledger,
};
use kamerton_cryptography::sha256_hex;
use std::error::Error;

fn event(
    configuration: &AdmittedConfiguration,
    record: &InitializationRecord,
    ledger: &NeuronResetGenerationLedger,
    cohort_offset: u64,
    generation: u32,
) -> Result<OptimizerResetEvent, Box<dyn Error>> {
    let coordinate = OptimizerResetCoordinate::new(0, 1);
    let cohort = super::super::reset_plan::intermediate_cohort_ordinal(
        configuration.model_configuration(),
        coordinate,
    )?;
    let root = record.sha256()?;
    let digest = sha256_hex(&encode_neuron_reset_generation_ledger(ledger)?);
    let before = "a".repeat(64);
    let after = "b".repeat(64);
    Ok(OptimizerResetEvent::new(
        OptimizerResetEventValues {
            action_identity_sha256: &before,
            initialization_event_identity_sha256: &root,
            policy_identity_sha256: None,
            parameter_seed: "0x0000000000000123",
            optimizer_variant_identifier: "adamw32",
            pre_parameter_generation_id: &before,
            post_parameter_generation_id: &after,
            pre_generation_ledger_sha256: &before,
            post_generation_ledger_sha256: &digest,
        },
        vec![OptimizerResetEventSlice::new(
            OptimizerResetSelection::new(coordinate, cohort + cohort_offset, generation),
            before.clone(),
            before.clone(),
            before.clone(),
        )],
    )?)
}

#[test]
fn should_bind_current_saved_event_but_reject_foreign_superseded_or_wrong_cohort_history()
-> Result<(), Box<dyn Error>> {
    // Given: retained initialization metadata and a nonempty ledger at generation two.
    let configuration = crate::backend_adapter::training_configuration(OptimizerVariant::AdamW32)?;
    let record = crate::test_support::initialization_record(&configuration, &"a".repeat(64))?;
    let ledger = NeuronResetGenerationLedger::new(
        &record.sha256()?,
        vec![NeuronResetGenerationEntry::new(0, 1, 2)?],
    )?;
    let digest = sha256_hex(&encode_neuron_reset_generation_ledger(&ledger)?);
    let current = event(&configuration, &record, &ledger, 0, 2)?;
    // When: join the saved current event to its exact ledger authority.
    let observed = require_reset_lineage(&configuration, &record, &ledger, &digest, &current);
    // Then: opaque post-reset generation is adopted, while foreign or stale history refuses.
    assert_eq!(observed, Ok(()));
    assert!(
        require_reset_lineage(&configuration, &record, &ledger, &"f".repeat(64), &current).is_err()
    );
    assert!(
        require_reset_lineage(
            &configuration,
            &record,
            &ledger,
            &digest,
            &event(&configuration, &record, &ledger, 0, 1)?
        )
        .is_err()
    );
    assert!(
        require_reset_lineage(
            &configuration,
            &record,
            &ledger,
            &digest,
            &event(&configuration, &record, &ledger, 1, 2)?
        )
        .is_err()
    );
    let foreign = NeuronResetGenerationLedger::new(&"f".repeat(64), ledger.entries().to_vec())?;
    assert!(require_reset_lineage(&configuration, &record, &foreign, &digest, &current).is_err());
    Ok(())
}
