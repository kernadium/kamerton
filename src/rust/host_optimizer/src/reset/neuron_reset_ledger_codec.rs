//! Exact bounded codec delegating canonical neuron-reset-generation wire grammar to `kamerton-contracts`.

use kamerton_contracts::v1::{
    MAXIMUM_NEURON_RESET_GENERATION, NeuronResetGenerationEntry, NeuronResetGenerationLedger,
    decode_neuron_reset_generation_ledger, encode_neuron_reset_generation_ledger,
    maximum_neuron_reset_generation_ledger_byte_count, neuron_reset_generation_ledger_byte_count,
};
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time};

use crate::configuration::ParameterShapePlan;

use super::OptimizerStateCodecError;
use super::cohort_layout::CohortLayout;
use super::state_artifact::PayloadIdentity;

pub(super) fn validate_ledger(
    plan: &ParameterShapePlan,
    ledger: &NeuronResetGenerationLedger,
) -> Result<CohortLayout, OptimizerStateCodecError> {
    if !is_lowercase_sha256_hex(ledger.initialization_event_identity_sha256())
        || !ledger
            .entries()
            .windows(2)
            .all(|pair| strictly_after(pair[0], pair[1]))
    {
        return Err(OptimizerStateCodecError::InvalidNeuronResetLedger);
    }
    let layout = CohortLayout::derive(plan)?;
    if ledger.entries().iter().any(|entry| {
        entry.block_number() >= layout.block_count
            || entry.intermediate_index() >= layout.intermediate_width
            || !(1..=MAXIMUM_NEURON_RESET_GENERATION).contains(&entry.neuron_reset_generation())
    }) {
        return Err(OptimizerStateCodecError::InvalidNeuronResetLedger);
    }
    Ok(layout)
}

pub(super) fn encode_ledger(
    plan: &ParameterShapePlan,
    ledger: &NeuronResetGenerationLedger,
) -> Result<Vec<u8>, OptimizerStateCodecError> {
    validate_ledger(plan, ledger)?;
    let measured = neuron_reset_generation_ledger_byte_count(ledger)?;
    if measured > maximum_ledger_byte_count(plan)? {
        return Err(OptimizerStateCodecError::NeuronResetLedgerResourceBound);
    }
    encode_neuron_reset_generation_ledger(ledger).map_err(Into::into)
}

pub(super) fn measured_ledger_byte_count(
    plan: &ParameterShapePlan,
    ledger: &NeuronResetGenerationLedger,
) -> Result<u64, OptimizerStateCodecError> {
    validate_ledger(plan, ledger)?;
    neuron_reset_generation_ledger_byte_count(ledger).map_err(Into::into)
}

pub(super) fn decode_ledger(
    plan: &ParameterShapePlan,
    bytes: &[u8],
    identity: &PayloadIdentity,
) -> Result<NeuronResetGenerationLedger, OptimizerStateCodecError> {
    authenticate_ledger(plan, bytes, identity)?;
    let ledger = decode_neuron_reset_generation_ledger(bytes)?;
    validate_ledger(plan, &ledger)?;
    Ok(ledger)
}

pub(super) fn maximum_ledger_byte_count(
    plan: &ParameterShapePlan,
) -> Result<u64, OptimizerStateCodecError> {
    let layout = CohortLayout::derive(plan)?;
    maximum_neuron_reset_generation_ledger_byte_count(layout.block_count, layout.intermediate_width)
        .map_err(Into::into)
}

fn authenticate_ledger(
    plan: &ParameterShapePlan,
    bytes: &[u8],
    identity: &PayloadIdentity,
) -> Result<(), OptimizerStateCodecError> {
    let maximum = maximum_ledger_byte_count(plan)?;
    if identity.byte_count() == 0 || identity.byte_count() > maximum {
        return Err(OptimizerStateCodecError::NeuronResetLedgerResourceBound);
    }
    let actual =
        u64::try_from(bytes.len()).map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
    if actual != identity.byte_count() {
        return Err(
            OptimizerStateCodecError::NeuronResetLedgerByteCountMismatch {
                declared: identity.byte_count(),
                actual,
            },
        );
    }
    let observed = sha256_hex(bytes);
    if !sha256_hex_eq_constant_time(&observed, identity.sha256()) {
        return Err(OptimizerStateCodecError::NeuronResetLedgerAuthenticationFailed);
    }
    Ok(())
}

const fn strictly_after(
    prior: NeuronResetGenerationEntry,
    candidate: NeuronResetGenerationEntry,
) -> bool {
    candidate.block_number() > prior.block_number()
        || (candidate.block_number() == prior.block_number()
            && candidate.intermediate_index() > prior.intermediate_index())
}
