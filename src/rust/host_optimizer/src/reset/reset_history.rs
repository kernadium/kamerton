//! Saved-event lineage joins against already authenticated native initialization and ledger values.

use super::reset::find_recorded_generation;
use super::{
    NeuronResetGenerationLedger, OptimizerResetError, OptimizerResetEvent, PayloadIdentity,
};
use crate::configuration::{InitializationRecord, OptimizerVariant, ParameterShapePlan};
use kamerton_cryptography::sha256_hex;

/// Authenticates the required saved reset event iff the admitted generation ledger is nonempty.
///
/// The caller supplies the exact input event identity, not one recomputed from observed bytes.
/// Parameter-generation authority is separate: this history cannot substitute for a complete
/// checkpoint or producer report. Later optimizer updates do not change this historical event.
/// No weights are rematerialized and no producer-specific generation formula is reapplied.
///
/// # Errors
///
/// Refuses missing/unexpected history, invalid event bytes, or any plan/lineage/ledger join.
pub fn authenticate_reset_history(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    initialization: &InitializationRecord,
    ledger: &NeuronResetGenerationLedger,
    event: Option<(&[u8], &PayloadIdentity)>,
) -> Result<Option<OptimizerResetEvent>, OptimizerResetError> {
    super::neuron_reset_ledger_codec::validate_ledger(plan, ledger)?;
    initialization
        .require_training_lineage(
            plan.model_configuration(),
            ledger.initialization_event_identity_sha256(),
        )
        .map_err(|_| OptimizerResetError::InvalidAuthority("ordinary initialization lineage"))?;
    match (ledger.entries().is_empty(), event) {
        (true, None) => Ok(None),
        (false, Some((bytes, identity))) => {
            let event = super::decode_reset_event(plan, bytes, identity)?;
            join(plan, variant, initialization, ledger, &event)?;
            Ok(Some(event))
        }
        _ => Err(OptimizerResetError::InvalidAuthority(
            "last reset event presence",
        )),
    }
}

fn join(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    initialization: &InitializationRecord,
    ledger: &NeuronResetGenerationLedger,
    event: &OptimizerResetEvent,
) -> Result<(), OptimizerResetError> {
    if event.optimizer_variant() != variant
        || event.initialization_event_identity_sha256()
            != ledger.initialization_event_identity_sha256()
        || event.parameter_seed() != format!("0x{:016x}", initialization.parameter_seed())
        || event.post_generation_ledger_sha256()
            != sha256_hex(&super::neuron_reset_ledger_codec::encode_ledger(
                plan, ledger,
            )?)
    {
        return Err(OptimizerResetError::InvalidAuthority(
            "last reset event lineage",
        ));
    }
    for slice in event.selected_slices() {
        let selection = slice.selection();
        let recorded =
            find_recorded_generation(ledger.entries(), selection.coordinate(), |entry| {
                (
                    entry.block_number(),
                    entry.intermediate_index(),
                    entry.neuron_reset_generation(),
                )
            })
            .ok_or(OptimizerResetError::InvalidAuthority(
                "last reset selected coordinate",
            ))?;
        if recorded != selection.neuron_reset_generation() {
            return Err(OptimizerResetError::InvalidAuthority(
                "last reset selected generation",
            ));
        }
    }
    Ok(())
}
