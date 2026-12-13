//! PROTOCOL-001 `state_lineage_inputs`: the previously produced reset event a state consumer
//! supplies as `last_reset_event` while its ledger has entries, bound to that current state.
//!
//! The event is authenticated, never executed again: its post-reset ledger is the current ledger,
//! its initialization identity and seed are the record's, its optimizer variant is the admitted
//! one, and each selected slice names a ledger coordinate at its recorded neuron reset generation
//! and the plan's update cohort. A later optimizer update changes parameters, not this event, so
//! its post-reset generation is not compared with the current generation.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_host_optimizer::reset::verify_event_slices;

use super::{
    CohortLayout, OptimizerNeuronResetGenerationLedger, OptimizerResetError, OptimizerResetEvent,
};

/// The current state one `last_reset_event` must describe.
pub(crate) struct ResetLineage<'a> {
    pub(crate) configuration: &'a AdmittedConfiguration,
    pub(crate) ledger: &'a OptimizerNeuronResetGenerationLedger,
    pub(crate) ledger_sha256: &'a str,
    pub(crate) parameter_seed_identity: &'a str,
}

/// Binds one decoded last reset event to the current ledger, lineage, seed, variant and plan.
///
/// # Errors
///
/// Refuses an event whose ledger, lineage, seed, variant, generation or cohort differs.
pub(crate) fn bind_last_reset_event(
    lineage: &ResetLineage<'_>,
    event: &OptimizerResetEvent,
) -> Result<(), OptimizerResetError> {
    let variant = lineage
        .configuration
        .optimizer_configuration()
        .map(|optimizer| optimizer.optimizer_variant());
    if event.post_generation_ledger_sha256() != lineage.ledger_sha256
        || event.initialization_event_identity_sha256()
            != lineage.ledger.initialization_event_identity_sha256()
        || event.parameter_seed() != lineage.parameter_seed_identity
        || Some(event.optimizer_variant()) != variant
    {
        return Err(OptimizerResetError::InvalidAuthority(
            "last reset event lineage",
        ));
    }
    let layout = CohortLayout::derive_from_model(lineage.configuration.model_configuration())?;
    if !verify_event_slices(
        event.selected_slices(),
        lineage.ledger.entries(),
        |entry| {
            (
                entry.block_number(),
                entry.intermediate_index(),
                entry.neuron_reset_generation(),
            )
        },
        |coordinate| {
            layout
                .intermediate_cohort_ordinal(
                    coordinate.block_number(),
                    coordinate.intermediate_index(),
                )
                .ok()
        },
    ) {
        return Err(OptimizerResetError::InvalidAuthority(
            "last reset event slices",
        ));
    }
    Ok(())
}
