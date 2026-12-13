//! Engine-owned saved-event authentication; consuming history never executes a reset.

use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
use kamerton_contracts::v1::{NeuronResetGenerationLedger, OptimizerResetEvent};
use kamerton_host_optimizer::reset::verify_event_slices;

#[cfg(test)]
#[path = "reset_lineage/when_saved_reset_is_joined_tests.rs"]
mod when_saved_reset_is_joined_tests;

pub(crate) fn require_reset_lineage(
    configuration: &AdmittedConfiguration,
    initialization: &InitializationRecord,
    ledger: &NeuronResetGenerationLedger,
    ledger_sha256: &str,
    event: &OptimizerResetEvent,
) -> Result<(), &'static str> {
    let variant = configuration
        .optimizer_configuration()
        .ok_or("reset lineage requires an optimizer")?
        .optimizer_variant()
        .identifier();
    if event.post_generation_ledger_sha256() != ledger_sha256
        || event.initialization_event_identity_sha256()
            != ledger.initialization_event_identity_sha256()
        || event.parameter_seed() != format!("0x{:016x}", initialization.parameter_seed())
        || event.optimizer_variant_identifier() != variant
    {
        return Err("last reset event does not bind the current lineage");
    }
    if !verify_event_slices(
        event.selected_slices(),
        ledger.entries(),
        |entry| {
            (
                entry.block_number(),
                entry.intermediate_index(),
                entry.neuron_reset_generation(),
            )
        },
        |coordinate| {
            super::reset_plan::intermediate_cohort_ordinal(
                configuration.model_configuration(),
                coordinate,
            )
            .ok()
        },
    ) {
        return Err("last reset event slice does not bind the current ledger and cohort");
    }
    Ok(())
}
