//! Runner-owned projection of resident optimizer state at an explicit checkpoint boundary.

use kamerton_configuration::{
    AdmittedConfiguration, OptimizerStateArtifact, OptimizerStateCompatibility,
    OptimizerStatePayloadIdentity, OptimizerVariant, ParameterShapePlan,
    encode_optimizer_state_artifact,
};
use kamerton_contracts::v1::{
    decode_neuron_reset_generation_ledger, encode_neuron_reset_generation_ledger,
};
use kamerton_cryptography::{sha256_hex, sha256_hex_eq_constant_time};
use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack, tensorpack_sha256};

use super::comparison_export::materialize_optimizer_state_tensorpack;
use crate::optimizer::authenticate_state;

use super::{BurnTrainingState, copy_text, require_live_authority};

#[path = "optimizer_dump/error.rs"]
mod error;
pub use error::BurnOptimizerStateDumpError;
#[path = "optimizer_dump/validation.rs"]
mod validation;
use validation::authenticate_state_records;

pub use kamerton_host_optimizer::resident::OptimizerStateDump as BurnOptimizerStateDump;

/// Materializes the complete live rust_burn optimizer state at an explicit checkpoint boundary.
///
/// The runner authenticates configuration, resident-lineage authority, optimizer inventory, and
/// reset continuity before explicit complete parameter and optimizer-state checkpoint readbacks.
/// The descriptor binds the live transaction generation, independently of the parameter content
/// fingerprint verified by the explicit readback. TensorPack and
/// descriptor bytes are returned only after authenticated private rereads and a final live-authority
/// check. This operation performs no file publication and is never used by ordinary training.
///
/// # Errors
///
/// Returns a typed configuration, authority, inventory, readback, numeric-domain, ledger,
/// TensorPack, descriptor, extent, or allocation refusal without exposing a partial checkpoint.
pub fn dump_optimizer_state(
    state: &BurnTrainingState,
) -> Result<BurnOptimizerStateDump, BurnOptimizerStateDumpError> {
    dump_optimizer_state_impl(state, None)
}

pub(crate) fn dump_optimizer_state_with_parameter_artifact(
    state: &BurnTrainingState,
    parameter_artifact: &crate::engine::BurnEngineStateArtifact,
) -> Result<BurnOptimizerStateDump, BurnOptimizerStateDumpError> {
    dump_optimizer_state_impl(state, Some(parameter_artifact))
}

fn dump_optimizer_state_impl(
    state: &BurnTrainingState,
    parameter_artifact: Option<&crate::engine::BurnEngineStateArtifact>,
) -> Result<BurnOptimizerStateDump, BurnOptimizerStateDumpError> {
    let _configuration_bytes = state.configuration.serialize()?;
    let optimizer = state
        .configuration
        .optimizer_configuration()
        .ok_or(super::BurnTrainingError::MissingOptimizerConfiguration)?;
    require_live_authority(state)?;
    let resident_generation = copy_text(state.engine.parameter_generation_id().as_str())?;
    let plan = ParameterShapePlan::new(state.configuration.model_configuration());
    authenticate_state(
        &plan,
        state.configuration.model_configuration(),
        optimizer.optimizer_variant(),
        &state.optimizer_state,
        &resident_generation,
    )?;
    authenticate_parameter_generation(state, &resident_generation, parameter_artifact)?;
    let ledger_bytes = authenticate_ledger(state)?;
    let materialized = materialize_optimizer_state_tensorpack(&state.optimizer_state)?;
    let state_sha256 = tensorpack_sha256(&materialized.bytes);
    let records = decode_tensorpack(
        &materialized.bytes,
        &state_sha256,
        TensorPackResourceBudget::new(
            u64::try_from(materialized.bytes.len())
                .map_err(|_error| BurnOptimizerStateDumpError::AllocationFailed)?,
            materialized.tensor_count,
            materialized.payload_byte_count,
        ),
    )?;
    if records.len()
        != usize::try_from(materialized.tensor_count)
            .map_err(|_error| BurnOptimizerStateDumpError::AllocationFailed)?
    {
        return Err(BurnOptimizerStateDumpError::AuthorityChanged);
    }
    authenticate_state_records(&state.optimizer_state, &records)?;
    let ledger_sha256 = copy_text(state.generation_ledger_sha256())?;
    let descriptor_bytes = descriptor(DescriptorInputs {
        configuration: &state.configuration,
        optimizer_variant: optimizer.optimizer_variant(),
        generation: &resident_generation,
        state_bytes: &materialized.bytes,
        state_sha256: &state_sha256,
        ledger_bytes: &ledger_bytes,
        ledger_sha256: &ledger_sha256,
    })?;
    require_live_authority(state)?;
    if !sha256_hex_eq_constant_time(
        &resident_generation,
        state.engine.parameter_generation_id().as_str(),
    ) {
        return Err(BurnOptimizerStateDumpError::AuthorityChanged);
    }
    BurnOptimizerStateDump::from_owned_with_member_sha256s(
        descriptor_bytes,
        materialized.bytes,
        ledger_bytes,
        state_sha256,
        ledger_sha256,
    )
    .map_err(|_error| BurnOptimizerStateDumpError::AllocationFailed)
}

fn authenticate_parameter_generation(
    state: &BurnTrainingState,
    resident_generation: &str,
    parameter_artifact: Option<&crate::engine::BurnEngineStateArtifact>,
) -> Result<(), BurnOptimizerStateDumpError> {
    if let Some(artifact) = parameter_artifact {
        if !sha256_hex_eq_constant_time(
            artifact.parameter_generation_id().as_str(),
            resident_generation,
        ) {
            return Err(BurnOptimizerStateDumpError::AuthorityChanged);
        }
        return Ok(());
    }
    let _parameter_content = crate::engine::dump_state(&state.engine)?
        .artifact()
        .parameter_generation_id()
        .clone();
    Ok(())
}

fn authenticate_ledger(state: &BurnTrainingState) -> Result<Vec<u8>, BurnOptimizerStateDumpError> {
    let payload = state.generation_ledger_payload();
    if !sha256_hex_eq_constant_time(&sha256_hex(payload), state.generation_ledger_sha256()) {
        return Err(BurnOptimizerStateDumpError::AuthorityChanged);
    }
    let ledger = decode_neuron_reset_generation_ledger(payload)?;
    if ledger.initialization_event_identity_sha256() != state.initialization_event_identity_sha256()
        || encode_neuron_reset_generation_ledger(&ledger)? != payload
    {
        return Err(BurnOptimizerStateDumpError::AuthorityChanged);
    }
    fallible_copy(payload)
}

struct DescriptorInputs<'input> {
    configuration: &'input AdmittedConfiguration,
    optimizer_variant: OptimizerVariant,
    generation: &'input str,
    state_bytes: &'input [u8],
    state_sha256: &'input str,
    ledger_bytes: &'input [u8],
    ledger_sha256: &'input str,
}

fn descriptor(inputs: DescriptorInputs<'_>) -> Result<Vec<u8>, BurnOptimizerStateDumpError> {
    let state_identity = OptimizerStatePayloadIdentity::new(
        u64::try_from(inputs.state_bytes.len())
            .map_err(|_error| BurnOptimizerStateDumpError::AllocationFailed)?,
        inputs.state_sha256,
    )?;
    let ledger_identity = OptimizerStatePayloadIdentity::new(
        u64::try_from(inputs.ledger_bytes.len())
            .map_err(|_error| BurnOptimizerStateDumpError::AllocationFailed)?,
        inputs.ledger_sha256,
    )?;
    let values = OptimizerStateArtifact::new(
        inputs.configuration.configuration_sha256(),
        OptimizerStateCompatibility::derive(inputs.configuration)?,
        inputs.optimizer_variant,
        inputs.generation,
        state_identity,
        ledger_identity,
    )?;
    Ok(encode_optimizer_state_artifact(&values)?)
}

fn fallible_copy(bytes: &[u8]) -> Result<Vec<u8>, BurnOptimizerStateDumpError> {
    let mut copied = Vec::new();
    copied
        .try_reserve_exact(bytes.len())
        .map_err(|_error| BurnOptimizerStateDumpError::AllocationFailed)?;
    copied.extend_from_slice(bytes);
    Ok(copied)
}

#[cfg(all(test, feature = "rocm"))]
#[path = "optimizer_dump/when_optimizer_state_is_dumped_tests.rs"]
mod when_optimizer_state_is_dumped_tests;
