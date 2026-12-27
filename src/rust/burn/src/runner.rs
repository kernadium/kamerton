//! Runner-owned atomic composition of one live rust_burn selected-runtime training state.

use std::rc::{Rc, Weak};

use burn::tensor::Device;
use kamerton_configuration::AdmittedConfiguration;
#[cfg(test)]
use kamerton_contracts::v1::TensorShape;
use kamerton_cryptography::sha256_hex_eq_constant_time;

use crate::backend_adapter::{BurnOptimizerContext, BurnOptimizerProgramCache};
use crate::engine::{
    BurnActivationCache, BurnGraphBackwardError, BurnGraphForwardResult, BurnGraphTarget,
    BurnParameterGenerationId, BurnParameterRegistry, InitializedBurnEngine, backward_resident,
};
use crate::optimizer::create_state;

pub(crate) mod diagnostic_snapshot;
mod parameter_inventory;
use parameter_inventory::require_parameter_plan;
mod error;
pub use error::BurnTrainingError;
mod candidate_authority;
pub(crate) mod comparison_export;
#[path = "runner/optimizer/optimizer_dump.rs"]
pub(crate) mod optimizer_dump;
mod resident_training;
#[cfg(all(test, feature = "cpu"))]
mod when_nonfinite_candidate_is_admitted_tests;
use candidate_authority::require_candidate;
pub use optimizer_dump::{
    BurnOptimizerStateDump, BurnOptimizerStateDumpError, dump_optimizer_state,
};
#[path = "runner/optimizer/optimizer_load.rs"]
mod optimizer_load;
pub use optimizer_load::{
    BurnOptimizerStateLoadArtifacts, BurnOptimizerStateLoadError, load_optimizer_state,
};
mod inspected_step;
#[path = "runner/optimizer/optimizer_reset.rs"]
mod optimizer_reset;
#[cfg(all(test, feature = "cpu"))]
pub(crate) use optimizer_reset::detected_reset_failure;
mod snapshot_step;
pub use optimizer_reset::BurnTrainingResetCandidate;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod reset_execution;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use reset_execution::{BurnOptimizerResetCandidate, reset_state};
mod step_execution;
pub(crate) use step_execution::{
    BurnOptimizerState, apply_step_resident, apply_step_resident_with_freeze, into_adoptable_step,
};
pub use step_execution::{BurnOptimizerStepCandidate, apply_step, apply_step_with_freeze};
mod reset_continuity;
use reset_continuity::BurnResetContinuity;

#[cfg(all(test, feature = "cpu"))]
mod when_cpu_training_is_executed_tests;
#[cfg(all(test, feature = "cpu"))]
mod when_inspected_step_is_prepared_tests;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
mod when_row_statistics_overflow_tests;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
mod when_training_payloads_remain_resident_tests;
#[cfg(all(test, feature = "rocm"))]
mod when_training_state_is_composed_tests;
#[cfg(all(test, feature = "rocm"))]
mod when_training_step_candidates_are_authenticated_tests;

struct PreparedStepState {
    device: Device,
    parameter_registry: BurnParameterRegistry,
    optimizer_state: BurnOptimizerState,
    batch_identity: String,
}

/// One complete, nonadopted resident parameter-and-optimizer generation.
///
/// Its private weak association names the exact optimizer-state snapshot consumed during
/// preparation without extending that snapshot's lifetime.
#[derive(Debug)]
pub struct BurnTrainingStepCandidate<Loss = f32> {
    source_parameter_generation_id: BurnParameterGenerationId,
    configuration_sha256: String,
    batch_identity: String,
    loss: Loss,
    device: Device,
    source_optimizer_state: Weak<BurnOptimizerState>,
    parameter_registry: BurnParameterRegistry,
    optimizer_state: BurnOptimizerState,
}

pub(super) trait CandidateLoss {
    fn require_finite(&self) -> Result<(), BurnTrainingError>;
}

impl CandidateLoss for f32 {
    fn require_finite(&self) -> Result<(), BurnTrainingError> {
        if self.is_finite() {
            Ok(())
        } else {
            Err(BurnTrainingError::Backward {
                source: BurnGraphBackwardError::NonFiniteBoundaryValue {
                    identity: "training candidate loss".into(),
                    index: 0,
                },
            })
        }
    }
}

impl CandidateLoss for crate::engine::BurnResidentLoss {
    fn require_finite(&self) -> Result<(), BurnTrainingError> {
        Ok(())
    }
}

impl BurnTrainingStepCandidate {
    /// Returns the finite fp32 loss observed at the bounded training receipt.
    #[must_use]
    pub const fn loss(&self) -> f32 {
        self.loss
    }
}

impl<Loss> BurnTrainingStepCandidate<Loss> {
    /// Returns the caller-authenticated input-plus-target batch identity.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.batch_identity
    }

    /// Returns the source parameter generation consumed by this candidate.
    #[must_use]
    pub const fn source_parameter_generation_id(&self) -> &BurnParameterGenerationId {
        &self.source_parameter_generation_id
    }

    /// Returns the complete fresh parameter generation without transferring ownership.
    #[must_use]
    pub const fn parameter_registry(&self) -> &BurnParameterRegistry {
        &self.parameter_registry
    }

    /// Returns the complete fresh optimizer generation without transferring ownership.
    #[must_use]
    pub const fn optimizer_state(&self) -> &BurnOptimizerState {
        &self.optimizer_state
    }
}

/// One live selected-backend rust_burn engine and optimizer generation owned by the runner.
///
/// Candidate preparation consumes the matching one-use backward tape once execution begins, but
/// does not mutate parameters or optimizer state. Adoption first authenticates the candidate's
/// captured source parameter generation, exact source optimizer-state owner, and complete
/// next-generation pair, then performs only infallible ownership moves. Every successful training
/// step or optimizer-state load installs a fresh state owner, so candidates prepared before that
/// replacement become stale even when checkpoint restore preserves the parameter lineage. A stale
/// or inconsistent candidate therefore preserves all live owners and any newer bfloat16 forward
/// cache.
///
/// This owner is deliberately single-threaded: its shared program-constant cache and the retained
/// Burn fusion/autodiff graph never cross a thread boundary.
///
/// This source candidate is unregistered and unattested. It makes no protocol, artifact,
/// optimizer-throughput, cache-lifecycle-beyond-rust_burn, or backend-admission claim.
#[derive(Debug)]
pub struct BurnTrainingState {
    configuration: AdmittedConfiguration,
    initialization_record: kamerton_configuration::InitializationRecord,
    optimizer_state_source_configuration_sha256: String,
    engine: InitializedBurnEngine,
    optimizer_state: Rc<BurnOptimizerState>,
    reset_continuity: BurnResetContinuity,
    optimizer_program_cache: Rc<BurnOptimizerProgramCache>,
}

impl BurnTrainingState {
    /// Authenticates the initialization record and its training lineage, takes
    /// ownership of an initialized selected-backend engine, and creates fresh optimizer state plus its empty
    /// reset-continuity ledger.
    ///
    /// # Errors
    ///
    /// Returns a typed configuration, route, inventory, allocation, or synchronization refusal
    /// before publishing a live training owner.
    pub fn new(
        configuration: AdmittedConfiguration,
        engine: InitializedBurnEngine,
        initialization_record: kamerton_configuration::InitializationRecord,
        initialization_event_identity_sha256: &str,
    ) -> Result<Self, BurnTrainingError> {
        require_configuration(&configuration, &engine)?;
        if configuration.optimizer_configuration().is_none() {
            return Err(BurnTrainingError::MissingOptimizerConfiguration);
        }
        initialization_record
            .require_training_lineage(
                configuration.model_configuration(),
                initialization_event_identity_sha256,
            )
            .map_err(|_| BurnTrainingError::InvalidInitializationEventIdentity)?;
        let reset_continuity = BurnResetContinuity::initial(initialization_event_identity_sha256)?;
        let optimizer_program_cache = Rc::new(BurnOptimizerProgramCache::default());
        let context =
            BurnOptimizerContext::with_program_cache(&engine, Rc::clone(&optimizer_program_cache))?;
        let optimizer_state = Rc::new(create_state(&configuration, &context, &context)?);
        require_live_generation(&engine, &optimizer_state)?;
        let optimizer_state_source_configuration_sha256 =
            copy_text(configuration.configuration_sha256())?;
        Ok(Self {
            configuration,
            initialization_record,
            optimizer_state_source_configuration_sha256,
            engine,
            optimizer_state,
            reset_continuity,
            optimizer_program_cache,
        })
    }

    /// Returns the exact admitted configuration owned by this runner state.
    #[must_use]
    pub const fn configuration(&self) -> &AdmittedConfiguration {
        &self.configuration
    }

    pub(crate) const fn initialization_record(
        &self,
    ) -> &kamerton_configuration::InitializationRecord {
        &self.initialization_record
    }

    /// Returns the current immutable engine owner.
    #[must_use]
    pub const fn engine(&self) -> &InitializedBurnEngine {
        &self.engine
    }

    #[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
    pub(crate) fn set_completion_primitive(
        &mut self,
        primitive: std::sync::Arc<dyn crate::engine::completion::BurnCompletionPrimitive>,
    ) {
        self.engine.set_completion_primitive(primitive);
    }

    /// Returns the current complete resident optimizer state.
    #[must_use]
    pub fn optimizer_state(&self) -> &BurnOptimizerState {
        self.optimizer_state.as_ref()
    }

    /// Returns the authenticated configuration identity of the current optimizer-state producer.
    #[must_use]
    pub fn optimizer_state_source_configuration_sha256(&self) -> &str {
        &self.optimizer_state_source_configuration_sha256
    }

    /// Returns the caller-authenticated initialization-event identity anchoring reset continuity.
    #[must_use]
    pub fn initialization_event_identity_sha256(&self) -> &str {
        self.reset_continuity.initialization_event_identity_sha256()
    }

    /// Returns exact canonical bytes for the live reset-continuity ledger.
    #[must_use]
    pub fn generation_ledger_payload(&self) -> &[u8] {
        self.reset_continuity.payload()
    }

    /// Returns the exact lowercase SHA-256 for the live reset-continuity ledger.
    #[must_use]
    pub fn generation_ledger_sha256(&self) -> &str {
        self.reset_continuity.sha256()
    }

    /// Returns the latest unconsumed bfloat16 forward cache, when present.
    #[must_use]
    pub fn activation_cache(&self) -> Option<&BurnActivationCache> {
        self.engine.activation_cache()
    }

    /// Consumes the matching tape and builds one complete private resident training candidate.
    ///
    /// Only the scalar loss and device completion receipts cross to the host. Parameter-gradient
    /// and candidate payloads remain resident. Prevalidation refusals preserve the latest forward
    /// authority; any refusal after reverse execution begins consumes that authority under rust_burn's
    /// existing one-use rule but leaves parameters and optimizer state unchanged.
    ///
    /// # Errors
    ///
    /// Returns a typed graph, fixed-matmul, optimizer, inventory, or allocation refusal before a
    /// candidate becomes observable.
    pub fn prepare_training_step(
        &mut self,
        forward_result: &BurnGraphForwardResult,
        target: &BurnGraphTarget<'_>,
        batch_identity: &str,
    ) -> Result<BurnTrainingStepCandidate, BurnTrainingError> {
        self.prepare_training_step_selected(forward_result, target, batch_identity, None)
    }

    /// Prepares the same resident reverse/update with an explicit authenticated cohort selection.
    ///
    /// # Errors
    /// Refuses a foreign selection before consuming the tape, or a normal native step failure.
    pub fn prepare_training_step_with_freeze(
        &mut self,
        forward_result: &BurnGraphForwardResult,
        target: &BurnGraphTarget<'_>,
        batch_identity: &str,
        freeze: &crate::optimizer::OptimizerFreezeSelection,
    ) -> Result<BurnTrainingStepCandidate, BurnTrainingError> {
        self.prepare_training_step_selected(forward_result, target, batch_identity, Some(freeze))
    }

    fn prepare_training_step_selected(
        &mut self,
        forward_result: &impl crate::engine::ForwardAuthority,
        target: &BurnGraphTarget<'_>,
        batch_identity: &str,
        freeze: Option<&crate::optimizer::OptimizerFreezeSelection>,
    ) -> Result<BurnTrainingStepCandidate, BurnTrainingError> {
        if let Some(freeze) = freeze {
            freeze.require_model(self.configuration.model_configuration())?;
        }
        let source_parameter_generation_id = self.engine.parameter_generation_id().clone();
        let resident = backward_resident(&mut self.engine, forward_result, target, batch_identity)?;
        let prepared = self.prepare_step_pair(
            resident.gradients(),
            || resident.matmul_failure_detail(),
            freeze,
        )?;
        self.build_candidate(source_parameter_generation_id, prepared, resident.loss())
    }

    fn prepare_step_pair(
        &self,
        gradients: &(impl crate::engine::BurnResidentGradientSource + ?Sized),
        matmul_failure_detail: impl FnOnce() -> Option<String>,
        freeze: Option<&crate::optimizer::OptimizerFreezeSelection>,
    ) -> Result<PreparedStepState, BurnTrainingError> {
        let device = self.engine.device().clone();
        let context = BurnOptimizerContext::with_program_cache(
            &self.engine,
            Rc::clone(&self.optimizer_program_cache),
        )?;
        let step = match freeze {
            Some(freeze) => apply_step_resident_with_freeze(
                &self.configuration,
                &context,
                gradients,
                &self.optimizer_state,
                freeze,
            ),
            None => apply_step_resident(
                &self.configuration,
                &context,
                gradients,
                &self.optimizer_state,
            ),
        };
        // Burn may defer the gradient-side projection launches until the optimizer completion
        // transaction consumes those resident tensors, after reverse setup.
        if let Some(detail) = matmul_failure_detail() {
            return Err(BurnGraphBackwardError::MatmulSetup { detail }.into());
        }
        let (parameter_registry, optimizer_state, batch_identity) = into_adoptable_step(step?)?;
        Ok(PreparedStepState {
            device,
            parameter_registry,
            optimizer_state,
            batch_identity,
        })
    }

    fn build_candidate<Loss: CandidateLoss>(
        &self,
        source_parameter_generation_id: BurnParameterGenerationId,
        prepared: PreparedStepState,
        loss: Loss,
    ) -> Result<BurnTrainingStepCandidate<Loss>, BurnTrainingError> {
        let PreparedStepState {
            device,
            parameter_registry,
            optimizer_state,
            batch_identity,
        } = prepared;
        let candidate = BurnTrainingStepCandidate {
            source_parameter_generation_id,
            configuration_sha256: copy_text(self.configuration.configuration_sha256())?,
            batch_identity,
            loss,
            device,
            source_optimizer_state: Rc::downgrade(&self.optimizer_state),
            parameter_registry,
            optimizer_state,
        };
        require_candidate(
            &self.configuration,
            &self.engine,
            &self.optimizer_state,
            &candidate,
        )?;
        Ok(candidate)
    }

    /// Atomically adopts one complete candidate prepared from the exact current parameter and
    /// optimizer-state owners.
    ///
    /// # Errors
    ///
    /// Returns a stale or inconsistent-candidate refusal before changing parameters, optimizer
    /// state, or the latest forward cache.
    pub fn adopt_training_step(
        &mut self,
        candidate: BurnTrainingStepCandidate,
    ) -> Result<(), BurnTrainingError> {
        self.adopt_candidate(candidate).map(|_| ())
    }

    pub(super) fn adopt_candidate<Loss: CandidateLoss>(
        &mut self,
        candidate: BurnTrainingStepCandidate<Loss>,
    ) -> Result<Loss, BurnTrainingError> {
        if !sha256_hex_eq_constant_time(
            candidate.source_parameter_generation_id.as_str(),
            self.engine.parameter_generation_id().as_str(),
        ) {
            return Err(BurnTrainingError::StaleCandidate);
        }
        require_live_generation(&self.engine, &self.optimizer_state)?;
        require_candidate(
            &self.configuration,
            &self.engine,
            &self.optimizer_state,
            &candidate,
        )?;
        let BurnTrainingStepCandidate {
            parameter_registry,
            optimizer_state,
            configuration_sha256,
            loss,
            ..
        } = candidate;
        self.optimizer_state = Rc::new(optimizer_state);
        self.optimizer_state_source_configuration_sha256 = configuration_sha256;
        self.engine.adopt_parameter_registry(parameter_registry);
        Ok(loss)
    }
}

fn require_configuration(
    configuration: &AdmittedConfiguration,
    engine: &InitializedBurnEngine,
) -> Result<(), BurnTrainingError> {
    if !sha256_hex_eq_constant_time(
        configuration.configuration_sha256(),
        engine.configuration_sha256(),
    ) || configuration.model_configuration() != &engine.model_configuration()
        || configuration.execution_configuration() != engine.execution_configuration()
    {
        return Err(BurnTrainingError::ConfigurationMismatch);
    }
    Ok(())
}

fn require_live_generation(
    engine: &InitializedBurnEngine,
    optimizer_state: &BurnOptimizerState,
) -> Result<(), BurnTrainingError> {
    if sha256_hex_eq_constant_time(
        engine.parameter_generation_id().as_str(),
        optimizer_state.parameter_generation_id(),
    ) {
        Ok(())
    } else {
        Err(BurnTrainingError::CandidateGenerationMismatch)
    }
}

fn require_live_authority(state: &BurnTrainingState) -> Result<(), BurnTrainingError> {
    require_configuration(&state.configuration, &state.engine)?;
    require_parameter_plan(&state.configuration, state.engine.parameter_registry())?;
    require_live_generation(&state.engine, &state.optimizer_state)
}

fn copy_text(value: &str) -> Result<String, BurnTrainingError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| BurnTrainingError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
