//! Runner-owned preparation and atomic adoption of complete rust_burn optimizer resets.

use std::rc::{Rc, Weak};

use burn::tensor::Device;
use kamerton_cryptography::sha256_hex_eq_constant_time;
use kamerton_host_optimizer::reset::{
    ResetActionSelection, ResetStateSnapshot, ResolvedResetAuthority,
};

use super::{BurnOptimizerResetCandidate, reset_state};
use crate::backend_adapter::BurnOptimizerContext;
use crate::engine::{BurnParameterGenerationId, BurnParameterRegistry};
use crate::optimizer::{
    OptimizerResetCoordinate, OptimizerResetMaterialProvider, OptimizerResetPublication,
};
use crate::runner::BurnOptimizerState;

use super::{
    BurnResetContinuity, BurnTrainingError, BurnTrainingState, copy_text, require_live_authority,
    require_parameter_plan,
};

/// One complete, nonadopted reset candidate bound to an exact live rust_burn owner snapshot.
#[derive(Debug)]
pub struct BurnTrainingResetCandidate {
    source_parameter_generation_id: BurnParameterGenerationId,
    configuration_sha256: String,
    device: Device,
    source_optimizer_state: Weak<BurnOptimizerState>,
    candidate: BurnOptimizerResetCandidate,
}

impl BurnTrainingResetCandidate {
    /// Returns the complete fresh parameter generation without transferring ownership.
    #[must_use]
    pub const fn parameter_registry(&self) -> &BurnParameterRegistry {
        self.candidate.parameter_registry()
    }

    /// Returns the complete fresh optimizer state without transferring ownership.
    #[must_use]
    pub const fn optimizer_state(&self) -> &BurnOptimizerState {
        self.candidate.optimizer_state()
    }

    /// Returns the advanced ledger and immutable reset event.
    #[must_use]
    pub const fn publication(&self) -> &OptimizerResetPublication {
        self.candidate.publication()
    }
}

impl BurnTrainingState {
    /// Returns the most recently adopted reset publication, when one exists.
    #[must_use]
    pub const fn last_reset_publication(&self) -> Option<&OptimizerResetPublication> {
        self.reset_continuity.publication()
    }

    /// Builds a complete reset candidate from the current parameter, optimizer, and ledger owner.
    ///
    /// # Errors
    ///
    /// Returns a typed reset or live-authority refusal without changing any live owner or cache.
    pub fn prepare_optimizer_reset<Provider>(
        &self,
        selected_coordinates: &[OptimizerResetCoordinate],
        action_identity_sha256: &str,
        policy_identity_sha256: Option<&str>,
        material_provider: &Provider,
    ) -> Result<BurnTrainingResetCandidate, BurnTrainingError>
    where
        Provider: OptimizerResetMaterialProvider + ?Sized,
    {
        require_live_authority(self)?;
        let authority = ResolvedResetAuthority::resolve(&self.initialization_record)
            .map_err(crate::optimizer::OptimizerResetError::InvalidAuthority)?;
        let request = authority.request(
            self.reset_state_snapshot(),
            ResetActionSelection {
                selected_coordinates,
                action_identity_sha256,
                policy_identity_sha256,
            },
        );
        let context = BurnOptimizerContext::with_program_cache(
            &self.engine,
            Rc::clone(&self.optimizer_program_cache),
        )?;
        let candidate = BurnTrainingResetCandidate {
            source_parameter_generation_id: self.engine.parameter_generation_id().clone(),
            configuration_sha256: copy_text(self.configuration.configuration_sha256())?,
            device: self.engine.device().clone(),
            source_optimizer_state: Rc::downgrade(&self.optimizer_state),
            candidate: reset_state(
                &self.configuration,
                &context,
                &self.optimizer_state,
                self.reset_continuity.ledger(),
                request,
                material_provider,
            )?,
        };
        require_reset_candidate(self, &candidate)?;
        Ok(candidate)
    }

    /// Atomically adopts one current-owner parameter, optimizer, ledger, and event candidate.
    ///
    /// # Errors
    ///
    /// Returns a stale or inconsistent-candidate refusal before any live ownership move.
    pub fn adopt_optimizer_reset(
        &mut self,
        candidate: BurnTrainingResetCandidate,
    ) -> Result<(), BurnTrainingError> {
        require_live_authority(self)?;
        require_reset_candidate(self, &candidate)?;
        let (parameter_registry, optimizer_state, publication) = candidate.candidate.into_parts();
        self.optimizer_state = Rc::new(optimizer_state);
        self.optimizer_state_source_configuration_sha256 = candidate.configuration_sha256;
        self.reset_continuity = BurnResetContinuity::completed(publication);
        self.engine.adopt_parameter_registry(parameter_registry);
        Ok(())
    }

    fn reset_state_snapshot(&self) -> ResetStateSnapshot<'_> {
        ResetStateSnapshot {
            configuration: &self.configuration,
            initialization_record: &self.initialization_record,
            current_parameter_generation_id: self.engine.parameter_generation_id().as_str(),
            continuity: self.reset_continuity.snapshot(),
        }
    }
}

fn require_reset_candidate(
    state: &BurnTrainingState,
    candidate: &BurnTrainingResetCandidate,
) -> Result<(), BurnTrainingError> {
    if !sha256_hex_eq_constant_time(
        candidate.source_parameter_generation_id.as_str(),
        state.engine.parameter_generation_id().as_str(),
    ) {
        return Err(BurnTrainingError::StaleCandidate);
    }
    if !sha256_hex_eq_constant_time(
        &candidate.configuration_sha256,
        state.configuration.configuration_sha256(),
    ) {
        return Err(BurnTrainingError::CandidateMismatch);
    }
    if candidate.device != *state.engine.device() {
        return Err(BurnTrainingError::CandidateDeviceMismatch);
    }
    if !candidate
        .source_optimizer_state
        .upgrade()
        .is_some_and(|source| Rc::ptr_eq(&source, &state.optimizer_state))
    {
        return Err(BurnTrainingError::CandidateOptimizerStateMismatch);
    }
    require_reset_evidence(state, &candidate.candidate)
}

fn require_reset_evidence(
    state: &BurnTrainingState,
    candidate: &BurnOptimizerResetCandidate,
) -> Result<(), BurnTrainingError> {
    let optimizer = state
        .configuration
        .optimizer_configuration()
        .ok_or(BurnTrainingError::MissingOptimizerConfiguration)?;
    let generation = candidate.parameter_registry().generation_id().as_str();
    let event = candidate.publication().event();
    let valid = sha256_hex_eq_constant_time(
        generation,
        candidate.optimizer_state().parameter_generation_id(),
    ) && sha256_hex_eq_constant_time(
        event.pre_parameter_generation_id(),
        state.engine.parameter_generation_id().as_str(),
    ) && sha256_hex_eq_constant_time(event.post_parameter_generation_id(), generation)
        && sha256_hex_eq_constant_time(
            event.pre_generation_ledger_sha256(),
            state.reset_continuity.sha256(),
        )
        && sha256_hex_eq_constant_time(
            event.post_generation_ledger_sha256(),
            candidate.publication().generation_ledger_sha256(),
        )
        && event.optimizer_variant() == optimizer.optimizer_variant()
        && candidate.optimizer_state().optimizer_variant() == optimizer.optimizer_variant();
    if valid {
        require_parameter_plan(&state.configuration, candidate.parameter_registry())
    } else {
        Err(BurnTrainingError::CandidateResetEvidenceMismatch)
    }
}

#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
#[path = "optimizer_reset/tests.rs"]
mod when_optimizer_reset_is_exercised_tests;
#[cfg(all(test, feature = "cpu"))]
pub(crate) use when_optimizer_reset_is_exercised_tests::detected_reset_failure;
