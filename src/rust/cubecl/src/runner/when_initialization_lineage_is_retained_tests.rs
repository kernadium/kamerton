//! Native training admission and reset seed joins against the retained ordinary lineage.

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{InitializationRecord, OptimizerVariant, ParameterShapePlan};
use kamerton_cryptography::sha256_hex;
use std::error::Error;

use super::when_training_state_is_composed_tests::training_state;
use super::{CubeClTrainingAdoptionError, CubeClTrainingState};
use crate::engine::optimizer_reset_test_support::{
    DeterministicMaterialProvider, ProviderFault, reset_request,
};
use crate::engine::test_support::initialization_input;
use crate::optimizer::{OptimizerResetCoordinate, OptimizerResetError, OptimizerStateLoadError};

#[test]
fn should_refuse_a_different_record_when_training_ledger_retains_original_root()
-> Result<(), Box<dyn Error>> {
    // Given: a complete live native fixture and another valid record with a different seed.
    let state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let original = state.initialization_record();
    let changed = InitializationRecord::create(
        state.configuration().model_configuration(),
        &initialization_input(1)?,
        original.parameter_tensorpack().clone(),
        original.parameter_generation_id(),
        original.initial_state_tensorpack().cloned(),
    )?;
    let ledger = state.reset_continuity.ledger().clone();
    // When: a new runner owner tries to join that record to the unchanged training ledger.
    let observed = CubeClTrainingState::new(
        state.configuration,
        changed,
        state.engine,
        state.optimizer_state,
        ledger,
    );
    // Then: no owner is published with a mismatched initialization root.
    assert!(matches!(
        observed,
        Err(CubeClTrainingAdoptionError::CandidateEvidenceMismatch)
    ));
    Ok(())
}

#[test]
fn should_refuse_a_different_seed_when_reset_uses_authenticated_lineage()
-> Result<(), Box<dyn Error>> {
    // Given: authenticated native owners and a request that changes only the claimed seed.
    let state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let before = crate::engine::dump_state(state.engine())?.bytes().to_vec();
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    let provider = DeterministicMaterialProvider::new(
        ParameterShapePlan::new(state.configuration().model_configuration()),
        ProviderFault::None,
    );
    let ledger = state.reset_continuity.payload();
    let ledger_sha256 = sha256_hex(ledger);
    let mut request = reset_request(
        state.configuration(),
        (
            state.initialization_record(),
            state
                .reset_continuity
                .ledger()
                .initialization_event_identity_sha256(),
        ),
        state.engine().parameter_generation_id().as_str(),
        &coordinates,
        ledger,
        &ledger_sha256,
    )?;
    request.authorities.parameter_seed_identity = "0x0000000000000001";
    // When: reset validates the request before asking the material provider for any weights.
    let observed = crate::reset_state(
        state.engine(),
        state.configuration(),
        (state.optimizer_state(), state.reset_continuity.ledger()),
        request,
        &provider,
        &crate::engine::test_support::next_generation("reset-next")?,
    );
    // Then: the claimed seed cannot displace the ordinary initialization authority.
    assert!(matches!(
        observed,
        Err(OptimizerResetError::InvalidAuthority("seed or PRNG"))
    ));
    assert_eq!(provider.calls(), 0);
    assert_eq!(crate::engine::dump_state(state.engine())?.bytes(), before);
    assert_eq!(state.reset_continuity.payload(), ledger);
    Ok(())
}

#[test]
fn should_refuse_changed_beta_history_when_reset_target_is_incompatible()
-> Result<(), Box<dyn Error>> {
    // Given: authenticated source history and a target that changes its first beta identity.
    let state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let bytes = String::from_utf8(state.configuration().serialize()?)?
        .replace("\"beta_one\":0.8999999761581421", "\"beta_one\":0.5");
    let target = kamerton_configuration::AdmittedConfiguration::admit(
        bytes.as_bytes(),
        bytes.len() as u64,
        &sha256_hex(bytes.as_bytes()),
    )?;
    let before = crate::engine::dump_state(state.engine())?.bytes().to_vec();
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    let provider = DeterministicMaterialProvider::new(
        ParameterShapePlan::new(target.model_configuration()),
        ProviderFault::None,
    );
    let ledger = state.reset_continuity.payload();
    let ledger_sha256 = sha256_hex(ledger);
    let request = reset_request(
        &target,
        (
            state.initialization_record(),
            state
                .reset_continuity
                .ledger()
                .initialization_event_identity_sha256(),
        ),
        state.engine().parameter_generation_id().as_str(),
        &coordinates,
        ledger,
        &ledger_sha256,
    )?;
    // When: a reset attempts to reinterpret existing nonzero cohort history under the changed beta.
    let observed = crate::reset_state(
        state.engine(),
        &target,
        (state.optimizer_state(), state.reset_continuity.ledger()),
        request,
        &provider,
        &crate::engine::test_support::next_generation("reset-next")?,
    );
    // Then: compatibility refuses before materialization and source bytes/provenance stay unchanged.
    assert_eq!(
        observed.err(),
        Some(OptimizerResetError::Continuity(
            OptimizerStateLoadError::CompatibilityMismatch("beta_one"),
        ))
    );
    assert_eq!(provider.calls(), 0);
    assert_eq!(crate::engine::dump_state(state.engine())?.bytes(), before);
    assert_eq!(
        state.optimizer_state().source_state_configuration_sha256(),
        Some(state.configuration().configuration_sha256())
    );
    Ok(())
}
