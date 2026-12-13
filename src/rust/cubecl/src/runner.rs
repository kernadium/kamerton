//! Runner-owned atomic composition of one live rust_cubecl training state.

use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
use kamerton_cryptography::sha256_hex_eq_constant_time;
use kamerton_host_optimizer::reset::{
    ResetActionSelection, ResetStateSnapshot, ResolvedResetAuthority,
};
use std::sync::Arc;

mod resident_optimizer;
use crate::engine::{
    CubeClActivationCache, CubeClGradientRegistry, CubeClParameterGenerationId,
    CubeClParameterRegistry, InitializedCubeClEngine,
};
use crate::optimizer::{
    OptimizerFreezeSelection, OptimizerNeuronResetGenerationLedger, OptimizerResetMaterialProvider,
    OptimizerResetPublication,
};
pub use resident_optimizer::{
    CubeClOptimizerResetCandidate, CubeClOptimizerState, CubeClOptimizerStepCandidate, apply_step,
    reset_state,
};

mod error;
mod process;
mod reset_continuity;
mod reset_material;
use reset_continuity::ResetContinuity;
pub use reset_material::CubeClResetMaterialProvider;

pub use error::CubeClTrainingAdoptionError;
pub use process::{
    ArtifactPublicationError, ArtifactPublicationErrorCode, ArtifactPublicationPlan,
    ArtifactPublicationReceipt, ArtifactPublicationSource, DispatchRoute, DispatchSelection,
    ExecutionIdentityField, RequestDispatchError, RequestParseError, RequestParseFailureClass,
    dispatch, parse_request, publish_artifacts, run_process_with_source,
};

pub(crate) mod diagnostic_snapshot;
mod graph;
#[cfg(test)]
mod when_initialization_lineage_is_retained_tests;
#[cfg(test)]
mod when_last_reset_event_is_bound_tests;
#[cfg(test)]
mod when_reset_material_is_provided_tests;
#[cfg(test)]
mod when_training_payloads_remain_resident_tests;
#[cfg(test)]
pub(crate) mod when_training_state_is_composed_tests;

#[derive(Clone)]
struct AdoptionAuthority(Arc<()>);

impl AdoptionAuthority {
    fn fresh() -> Self {
        Self(Arc::new(()))
    }

    fn is_same(&self, candidate: &Self) -> bool {
        Arc::ptr_eq(&self.0, &candidate.0)
    }
}

/// One runner-bound optimizer-step candidate tied to an exact live-state epoch.
pub struct CubeClTrainingStepCandidate {
    source_authority: AdoptionAuthority,
    candidate: CubeClOptimizerStepCandidate,
}

impl CubeClTrainingStepCandidate {
    /// Returns the complete fresh parameter generation without transferring ownership.
    #[must_use]
    pub const fn parameter_registry(&self) -> &CubeClParameterRegistry {
        self.candidate.parameter_registry()
    }

    /// Returns the complete fresh optimizer state without transferring ownership.
    #[must_use]
    pub const fn optimizer_state(&self) -> &CubeClOptimizerState {
        self.candidate.optimizer_state()
    }
}

/// One runner-bound reset candidate carrying parameters, optimizer state, ledger, and event.
pub struct CubeClTrainingResetCandidate {
    source_authority: AdoptionAuthority,
    candidate: CubeClOptimizerResetCandidate,
}

impl CubeClTrainingResetCandidate {
    /// Returns the complete fresh parameter generation without transferring ownership.
    #[must_use]
    pub const fn parameter_registry(&self) -> &CubeClParameterRegistry {
        self.candidate.parameter_registry()
    }

    /// Returns the complete fresh optimizer state without transferring ownership.
    #[must_use]
    pub const fn optimizer_state(&self) -> &CubeClOptimizerState {
        self.candidate.optimizer_state()
    }

    /// Returns the complete advanced ledger and reset-event publication candidate.
    #[must_use]
    pub const fn publication(&self) -> &OptimizerResetPublication {
        self.candidate.publication()
    }
}

/// One live rust_cubecl engine, optimizer state, and reset-continuity snapshot owned by the runner.
///
/// Candidate construction is nonmutating. Adoption requires the opaque source epoch captured by
/// construction, so a sibling candidate becomes stale after any successful adoption even when an
/// all-frozen optimizer step leaves every parameter bit, and so the content fingerprint, unchanged.
pub struct CubeClTrainingState {
    configuration: AdmittedConfiguration,
    initialization_record: InitializationRecord,
    engine: InitializedCubeClEngine,
    optimizer_state: CubeClOptimizerState,
    reset_continuity: ResetContinuity,
    adoption_authority: AdoptionAuthority,
}

impl CubeClTrainingState {
    /// Authenticates and takes ownership of one complete initial training snapshot.
    ///
    /// # Errors
    ///
    /// Returns a typed configuration, optimizer-variant, parameter-generation, or continuity-codec
    /// refusal before a live state is published.
    pub fn new(
        configuration: AdmittedConfiguration,
        initialization_record: InitializationRecord,
        engine: InitializedCubeClEngine,
        optimizer_state: CubeClOptimizerState,
        neuron_reset_ledger: OptimizerNeuronResetGenerationLedger,
    ) -> Result<Self, CubeClTrainingAdoptionError> {
        if engine.model_configuration() != *configuration.model_configuration() {
            return Err(CubeClTrainingAdoptionError::ConfigurationMismatch);
        }
        initialization_record
            .require_training_lineage(
                configuration.model_configuration(),
                neuron_reset_ledger.initialization_event_identity_sha256(),
            )
            .map_err(|_| CubeClTrainingAdoptionError::CandidateEvidenceMismatch)?;
        let optimizer_configuration = configuration
            .optimizer_configuration()
            .ok_or(CubeClTrainingAdoptionError::MissingOptimizerConfiguration)?;
        if optimizer_state.optimizer_variant() != optimizer_configuration.optimizer_variant() {
            return Err(CubeClTrainingAdoptionError::OptimizerVariantMismatch);
        }
        require_generation_pair(engine.parameter_registry(), &optimizer_state)?;
        let reset_continuity = ResetContinuity::initial(neuron_reset_ledger)?;
        Ok(Self {
            configuration,
            initialization_record,
            engine,
            optimizer_state,
            reset_continuity,
            adoption_authority: AdoptionAuthority::fresh(),
        })
    }

    /// Returns the exact admitted configuration owned by this training state.
    #[must_use]
    pub const fn configuration(&self) -> &AdmittedConfiguration {
        &self.configuration
    }

    /// Returns the authenticated ordinary initialization lineage retained for reset joins.
    #[must_use]
    pub const fn initialization_record(&self) -> &InitializationRecord {
        &self.initialization_record
    }

    /// Returns the live engine through an immutable observation boundary.
    #[must_use]
    pub const fn engine(&self) -> &InitializedCubeClEngine {
        &self.engine
    }

    #[cfg(test)]
    pub(crate) fn set_completion_primitive(
        &mut self,
        primitive: Arc<dyn crate::engine::completion::CubeClCompletionPrimitive>,
    ) {
        self.engine.set_completion_primitive(primitive);
    }

    /// Returns the complete live optimizer state through an immutable observation boundary.
    #[must_use]
    pub const fn optimizer_state(&self) -> &CubeClOptimizerState {
        &self.optimizer_state
    }

    /// Returns the live reset-continuity ledger.
    #[must_use]
    pub const fn neuron_reset_ledger(&self) -> &OptimizerNeuronResetGenerationLedger {
        self.reset_continuity.ledger()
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

    /// Returns the most recently adopted reset publication, when a reset has completed.
    #[must_use]
    pub const fn last_reset_publication(&self) -> Option<&OptimizerResetPublication> {
        self.reset_continuity.publication()
    }

    /// Returns the current live activation cache, when a forward authority remains outstanding.
    #[must_use]
    pub const fn activation_cache(&self) -> Option<&CubeClActivationCache> {
        self.engine.activation_cache()
    }

    /// Builds a complete private optimizer-step candidate bound to the current runner epoch.
    ///
    /// `next_generation` is the runner's phase authority, derived from the transaction's exact
    /// identities; the step binds it to the candidate without recomputing it from parameter bytes.
    ///
    /// # Errors
    ///
    /// Returns a typed optimizer refusal without changing any live owner or cache.
    pub fn prepare_optimizer_step(
        &self,
        gradients: &CubeClGradientRegistry<impl Sized>,
        freeze_selection: &OptimizerFreezeSelection,
        next_generation: &CubeClParameterGenerationId,
    ) -> Result<CubeClTrainingStepCandidate, CubeClTrainingAdoptionError> {
        let optimizer_configuration = self
            .configuration
            .optimizer_configuration()
            .ok_or(CubeClTrainingAdoptionError::MissingOptimizerConfiguration)?;
        let source_authority = self.adoption_authority.clone();
        let candidate = apply_step(
            &self.engine,
            optimizer_configuration,
            (gradients, &self.optimizer_state),
            freeze_selection,
            next_generation,
        )?;
        Ok(CubeClTrainingStepCandidate {
            source_authority,
            candidate,
        })
    }

    /// Atomically adopts one current-epoch parameter-and-optimizer step candidate.
    ///
    /// # Errors
    ///
    /// Returns a stale or inconsistent-candidate refusal before changing live state or cache.
    pub fn adopt_optimizer_step(
        &mut self,
        candidate: CubeClTrainingStepCandidate,
    ) -> Result<(), CubeClTrainingAdoptionError> {
        self.require_current_authority(&candidate.source_authority)?;
        require_generation_pair(
            candidate.candidate.parameter_registry(),
            candidate.candidate.optimizer_state(),
        )?;
        let next_authority = AdoptionAuthority::fresh();
        let (parameter_registry, optimizer_state) = candidate.candidate.into_parts();
        self.optimizer_state = optimizer_state;
        self.engine.adopt_parameter_registry(parameter_registry);
        self.adoption_authority = next_authority;
        Ok(())
    }

    /// Builds a complete reset candidate from current parameters, optimizer state, and ledger.
    ///
    /// `next_generation` is the runner's phase authority for the reset: it becomes the reset
    /// parameters' and the event's post generation, and must differ from the current generation.
    ///
    /// # Errors
    ///
    /// Returns a typed reset refusal without changing any live owner, evidence, or cache.
    pub fn prepare_optimizer_reset<Provider>(
        &self,
        selected_coordinates: &[crate::optimizer::OptimizerResetCoordinate],
        (action_identity_sha256, policy_identity_sha256): (&str, Option<&str>),
        material_provider: &Provider,
        next_generation: &CubeClParameterGenerationId,
    ) -> Result<CubeClTrainingResetCandidate, CubeClTrainingAdoptionError>
    where
        Provider: OptimizerResetMaterialProvider + ?Sized,
    {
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
        let source_authority = self.adoption_authority.clone();
        let candidate = reset_state(
            &self.engine,
            &self.configuration,
            (&self.optimizer_state, self.reset_continuity.ledger()),
            request,
            material_provider,
            next_generation,
        )?;
        Ok(CubeClTrainingResetCandidate {
            source_authority,
            candidate,
        })
    }

    /// Atomically adopts one current-epoch parameter, optimizer, ledger, and event candidate.
    ///
    /// # Errors
    ///
    /// Returns a stale or inconsistent-candidate refusal before changing live state or cache.
    pub fn adopt_optimizer_reset(
        &mut self,
        candidate: CubeClTrainingResetCandidate,
    ) -> Result<(), CubeClTrainingAdoptionError> {
        self.require_current_authority(&candidate.source_authority)?;
        require_reset_candidate(self, &candidate.candidate)?;
        let next_authority = AdoptionAuthority::fresh();
        let (parameter_registry, optimizer_state, publication) = candidate.candidate.into_parts();
        let publication = Box::new(publication);
        self.optimizer_state = optimizer_state;
        self.reset_continuity = ResetContinuity::Completed(publication);
        self.engine.adopt_parameter_registry(parameter_registry);
        self.adoption_authority = next_authority;
        Ok(())
    }

    fn require_current_authority(
        &self,
        candidate: &AdoptionAuthority,
    ) -> Result<(), CubeClTrainingAdoptionError> {
        if self.adoption_authority.is_same(candidate) {
            Ok(())
        } else {
            Err(CubeClTrainingAdoptionError::StaleCandidate)
        }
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

fn require_generation_pair(
    parameters: &CubeClParameterRegistry,
    optimizer_state: &CubeClOptimizerState,
) -> Result<(), CubeClTrainingAdoptionError> {
    if sha256_hex_eq_constant_time(
        parameters.generation_id().as_str(),
        optimizer_state.parameter_generation_id(),
    ) {
        Ok(())
    } else {
        Err(CubeClTrainingAdoptionError::CandidateGenerationMismatch)
    }
}

fn require_reset_candidate(
    state: &CubeClTrainingState,
    candidate: &CubeClOptimizerResetCandidate,
) -> Result<(), CubeClTrainingAdoptionError> {
    require_generation_pair(candidate.parameter_registry(), candidate.optimizer_state())?;
    let publication = candidate.publication();
    let event = publication.event();
    let candidate_generation = candidate.parameter_registry().generation_id().as_str();
    let current_generation = state.engine.parameter_generation_id().as_str();
    let optimizer_configuration = state
        .configuration
        .optimizer_configuration()
        .ok_or(CubeClTrainingAdoptionError::MissingOptimizerConfiguration)?;
    let valid =
        sha256_hex_eq_constant_time(event.pre_parameter_generation_id(), current_generation)
            && sha256_hex_eq_constant_time(
                event.post_parameter_generation_id(),
                candidate_generation,
            )
            && sha256_hex_eq_constant_time(
                event.pre_generation_ledger_sha256(),
                state.reset_continuity.sha256(),
            )
            && sha256_hex_eq_constant_time(
                event.post_generation_ledger_sha256(),
                publication.generation_ledger_sha256(),
            )
            && event.optimizer_variant() == optimizer_configuration.optimizer_variant()
            && candidate.optimizer_state().optimizer_variant()
                == optimizer_configuration.optimizer_variant();
    if valid {
        Ok(())
    } else {
        Err(CubeClTrainingAdoptionError::CandidateEvidenceMismatch)
    }
}
