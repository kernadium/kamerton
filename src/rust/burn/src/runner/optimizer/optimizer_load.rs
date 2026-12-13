//! Runner-owned authenticated adoption of one complete resident optimizer checkpoint.

use std::rc::Rc;

use kamerton_configuration::{
    MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT, OptimizerStateCompatibility,
    decode_optimizer_state_artifact,
};
use kamerton_contracts::v1::{
    NeuronResetGenerationLedger, decode_neuron_reset_generation_ledger,
    maximum_neuron_reset_generation_ledger_byte_count,
};
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time};
use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack};

use crate::backend_adapter::BurnOptimizerContext;
use crate::optimizer::{load_optimizer_state_candidate, optimizer_state_tensorpack_budget};

use super::{BurnResetContinuity, BurnTrainingState, copy_text, require_live_authority};

#[path = "optimizer_load/error.rs"]
mod error;
pub use error::BurnOptimizerStateLoadError;

pub use kamerton_host_optimizer::resident::OptimizerStateLoadArtifacts as BurnOptimizerStateLoadArtifacts;

struct AuthenticatedMembers {
    source_configuration_sha256: String,
    state_sha256: String,
    ledger_sha256: String,
    state_budget: TensorPackResourceBudget,
}

/// Authenticates and atomically adopts a complete optimizer checkpoint on the live rust_burn device.
///
/// The descriptor, authenticated current transaction generation, both members, ledger coordinates,
/// TensorPack inventory, q8 representation, and role-specific numeric domains are validated before
/// the first upload. Parameter content is checked at an explicit complete checkpoint readback;
/// its fingerprint never substitutes for the transaction generation. Upload creates
/// a fresh private candidate on the current device. A final authority check precedes infallible
/// optimizer and continuity ownership moves; only successful adoption invalidates the prior forward
/// cache. This explicit checkpoint boundary does not participate in ordinary resident training.
///
/// # Errors
///
/// Returns a typed descriptor, authority, resource, codec, numeric, allocation, upload, or final
/// authority refusal while preserving the prior optimizer, ledger, and activation cache.
pub fn load_optimizer_state(
    state: &mut BurnTrainingState,
    artifacts: BurnOptimizerStateLoadArtifacts<'_>,
) -> Result<(), BurnOptimizerStateLoadError> {
    let _canonical_configuration = state.configuration.serialize()?;
    require_live_authority(state)?;
    let optimizer = state
        .configuration
        .optimizer_configuration()
        .ok_or(super::BurnTrainingError::MissingOptimizerConfiguration)?;
    let resident_generation = copy_text(state.engine.parameter_generation_id().as_str())?;
    authenticate_descriptor_identity(artifacts)?;
    let state_budget = optimizer_state_tensorpack_budget(&state.optimizer_state)?;
    let members = authenticate_artifacts(
        &state.configuration,
        optimizer.optimizer_variant().identifier(),
        &resident_generation,
        state_budget,
        artifacts,
    )?;
    authenticate_outer_resources(state, artifacts, state_budget)?;
    let ledger = authenticate_ledger(state, artifacts.neuron_reset_ledger_bytes())?;
    let ledger_payload = copy_bytes(artifacts.neuron_reset_ledger_bytes())?;
    let records = decode_tensorpack(
        artifacts.state_tensorpack_bytes(),
        &members.state_sha256,
        members.state_budget,
    )?;
    let _parameter_content = crate::engine::dump_state(&state.engine)?
        .artifact()
        .parameter_generation_id()
        .clone();
    let candidate = {
        let context = BurnOptimizerContext::with_program_cache(
            &state.engine,
            Rc::clone(&state.optimizer_program_cache),
        )
        .map_err(super::BurnTrainingError::from)?;
        load_optimizer_state_candidate(
            &state.configuration,
            &state.optimizer_state,
            &records,
            &context,
        )?
    };
    require_live_authority(state)?;
    if !sha256_hex_eq_constant_time(
        &resident_generation,
        state.engine.parameter_generation_id().as_str(),
    ) {
        return Err(BurnOptimizerStateLoadError::AuthorityChanged);
    }
    let continuity = BurnResetContinuity::from_authenticated_parts(
        ledger,
        ledger_payload,
        members.ledger_sha256,
    );
    state.optimizer_state = Rc::new(candidate);
    state.optimizer_state_source_configuration_sha256 = members.source_configuration_sha256;
    state.reset_continuity = continuity;
    state.engine.invalidate_activation_cache();
    Ok(())
}

fn authenticate_artifacts(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    optimizer_variant_id: &str,
    resident_generation: &str,
    state_budget: TensorPackResourceBudget,
    artifacts: BurnOptimizerStateLoadArtifacts<'_>,
) -> Result<AuthenticatedMembers, BurnOptimizerStateLoadError> {
    let state_sha256 = sha256_hex(artifacts.state_tensorpack_bytes());
    let ledger_sha256 = sha256_hex(artifacts.neuron_reset_ledger_bytes());
    let descriptor = decode_optimizer_state_artifact(
        artifacts.descriptor_bytes(),
        artifacts.descriptor_byte_count(),
        artifacts.descriptor_sha256(),
    )?;
    let compatibility = OptimizerStateCompatibility::derive(configuration)?;
    if let Some(field) = descriptor
        .optimizer_state_compatibility()
        .first_mismatch(&compatibility)
    {
        return Err(BurnOptimizerStateLoadError::CompatibilityMismatch(field));
    }
    if descriptor.optimizer_variant().identifier() != optimizer_variant_id
        || descriptor.parameter_generation_id() != resident_generation
    {
        return Err(BurnOptimizerStateLoadError::DescriptorMismatch);
    }
    if descriptor.state_tensorpack().byte_count() != byte_count(artifacts.state_tensorpack_bytes())?
        || descriptor.state_tensorpack().sha256() != state_sha256
        || descriptor.neuron_reset_generation_ledger().byte_count()
            != byte_count(artifacts.neuron_reset_ledger_bytes())?
        || descriptor.neuron_reset_generation_ledger().sha256() != ledger_sha256
    {
        return Err(BurnOptimizerStateLoadError::PayloadAuthenticationFailed);
    }
    Ok(AuthenticatedMembers {
        source_configuration_sha256: copy_text(descriptor.configuration_sha256())?,
        state_sha256,
        ledger_sha256,
        state_budget,
    })
}

fn authenticate_outer_resources(
    state: &BurnTrainingState,
    artifacts: BurnOptimizerStateLoadArtifacts<'_>,
    state_budget: TensorPackResourceBudget,
) -> Result<(), BurnOptimizerStateLoadError> {
    let actual_state = byte_count(artifacts.state_tensorpack_bytes())?;
    if actual_state != state_budget.maximum_file_byte_count() {
        return Err(BurnOptimizerStateLoadError::StateExtentMismatch {
            expected: state_budget.maximum_file_byte_count(),
            actual: actual_state,
        });
    }
    authenticate_ledger_extent(state, artifacts.neuron_reset_ledger_bytes())?;
    Ok(())
}

fn authenticate_descriptor_identity(
    artifacts: BurnOptimizerStateLoadArtifacts<'_>,
) -> Result<(), BurnOptimizerStateLoadError> {
    if artifacts.descriptor_byte_count() == 0
        || artifacts.descriptor_byte_count() > MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT
    {
        return Err(BurnOptimizerStateLoadError::DescriptorExtentOutOfBounds);
    }
    if !is_lowercase_sha256_hex(artifacts.descriptor_sha256()) {
        return Err(BurnOptimizerStateLoadError::InvalidDescriptorSha256);
    }
    let actual = byte_count(artifacts.descriptor_bytes())?;
    if actual != artifacts.descriptor_byte_count() {
        return Err(BurnOptimizerStateLoadError::DescriptorByteCountMismatch {
            declared: artifacts.descriptor_byte_count(),
            actual,
        });
    }
    if !sha256_hex_eq_constant_time(
        &sha256_hex(artifacts.descriptor_bytes()),
        artifacts.descriptor_sha256(),
    ) {
        return Err(BurnOptimizerStateLoadError::DescriptorAuthenticationFailed);
    }
    Ok(())
}

fn authenticate_ledger_extent(
    state: &BurnTrainingState,
    bytes: &[u8],
) -> Result<(), BurnOptimizerStateLoadError> {
    let model = state.configuration.model_configuration();
    let block_count = u64::try_from(model.block_count())
        .map_err(|_error| BurnOptimizerStateLoadError::LedgerExtentOutOfBounds)?;
    let intermediate_width = u64::try_from(model.intermediate_width())
        .map_err(|_error| BurnOptimizerStateLoadError::LedgerExtentOutOfBounds)?;
    let maximum =
        maximum_neuron_reset_generation_ledger_byte_count(block_count, intermediate_width)?;
    let actual = byte_count(bytes)?;
    if actual == 0 || actual > maximum {
        return Err(BurnOptimizerStateLoadError::LedgerExtentOutOfBounds);
    }
    Ok(())
}

fn authenticate_ledger(
    state: &BurnTrainingState,
    bytes: &[u8],
) -> Result<NeuronResetGenerationLedger, BurnOptimizerStateLoadError> {
    let ledger = decode_neuron_reset_generation_ledger(bytes)?;
    let model = state.configuration.model_configuration();
    let block_count = u64::try_from(model.block_count())
        .map_err(|_error| BurnOptimizerStateLoadError::LedgerExtentOutOfBounds)?;
    let intermediate_width = u64::try_from(model.intermediate_width())
        .map_err(|_error| BurnOptimizerStateLoadError::LedgerExtentOutOfBounds)?;
    if ledger.initialization_event_identity_sha256() != state.initialization_event_identity_sha256()
        || ledger.entries().iter().any(|entry| {
            entry.block_number() >= block_count || entry.intermediate_index() >= intermediate_width
        })
    {
        return Err(BurnOptimizerStateLoadError::AuthorityChanged);
    }
    Ok(ledger)
}

fn byte_count(bytes: &[u8]) -> Result<u64, BurnOptimizerStateLoadError> {
    u64::try_from(bytes.len()).map_err(|_error| BurnOptimizerStateLoadError::AllocationFailed)
}

fn copy_bytes(bytes: &[u8]) -> Result<Vec<u8>, BurnOptimizerStateLoadError> {
    let mut copied = Vec::new();
    copied
        .try_reserve_exact(bytes.len())
        .map_err(|_error| BurnOptimizerStateLoadError::AllocationFailed)?;
    copied.extend_from_slice(bytes);
    Ok(copied)
}

#[cfg(test)]
#[path = "optimizer_load/when_descriptor_is_joined_tests.rs"]
mod when_descriptor_is_joined_tests;
#[cfg(all(test, feature = "rocm"))]
#[path = "optimizer_load/when_optimizer_state_is_loaded_tests.rs"]
mod when_optimizer_state_is_loaded_tests;
