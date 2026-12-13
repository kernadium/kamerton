//! Consumer-owned ports and immutable values for one optimizer reset transaction.

use crate::configuration::InitializationRecord;

use super::{
    OptimizerParameterSource, OptimizerResetError, OptimizerResetEvent,
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerStateAndLedger,
};

pub use kamerton_contracts::v1::consumed_versions::neuron_reset_prng_identity;
/// Frozen current neuron reset event record schema identifier.
pub const RESET_EVENT_SCHEMA: &str = "kamerton.neuron-reset-event/v1";

pub use kamerton_contracts::v1::{
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY as RESET_CONFIGURATION_IDENTITY,
    OPTIMIZER_RESET_MATERIAL_PROVIDER_IDENTITY as RESET_MATERIAL_PROVIDER_IDENTITY,
    OPTIMIZER_RESET_MATERIAL_ROUTE_IDENTITY as RESET_MATERIAL_ROUTE_IDENTITY,
    OptimizerResetCoordinate, OptimizerResetSelection,
};

/// Complete current state and external authorities for one explicit reset action.
pub struct OptimizerResetRequest<'input> {
    pub(super) engine_id: &'input str,
    pub(super) parameter_source: &'input dyn OptimizerParameterSource,
    pub(super) current: &'input OptimizerStateAndLedger,
    pub(super) configuration_identity: &'input str,
    pub(super) configuration_sha256: &'input str,
    pub(super) current_parameter_generation_id: &'input str,
    pub(super) initialization_record: &'input InitializationRecord,
    pub(super) selected_coordinates: &'input [OptimizerResetCoordinate],
    pub(super) generation_ledger_payload: &'input [u8],
    pub(super) generation_ledger_sha256: &'input str,
    pub(super) action_identity_sha256: &'input str,
    pub(super) policy_identity_sha256: Option<&'input str>,
    pub(super) neuron_reset_prng_id: &'input str,
}

/// External identities and semantic law authenticated for one reset action.
#[derive(Clone, Copy, Debug)]
pub struct OptimizerResetAuthorityValues<'input> {
    /// Consumer-admitted engine identity for the private fresh-transaction hash domain.
    /// This is not serialized into the common event or used to reinterpret imported generations.
    pub engine_id: &'input str,
    /// Frozen configuration contract identity.
    pub configuration_identity: &'input str,
    /// Canonical configuration payload identity.
    pub configuration_sha256: &'input str,
    /// Current authenticated parameter-generation identity.
    pub current_parameter_generation_id: &'input str,
    /// Authenticated ordinary training initialization record owning the source seed and lineage.
    pub initialization_record: &'input InitializationRecord,
    /// Canonical current reset-ledger identity.
    pub generation_ledger_sha256: &'input str,
    /// Authenticated reset action identity.
    pub action_identity_sha256: &'input str,
    /// Optional authenticated reset-policy identity.
    pub policy_identity_sha256: Option<&'input str>,
    /// Explicit neuron reset law selected from the neutral semantic declaration.
    pub neuron_reset_prng_id: &'input str,
}

impl<'input> OptimizerResetRequest<'input> {
    /// Binds all current values and external authorities without mutating them.
    #[must_use]
    pub const fn new(
        parameter_source: &'input dyn OptimizerParameterSource,
        current: &'input OptimizerStateAndLedger,
        selected_coordinates: &'input [OptimizerResetCoordinate],
        generation_ledger_payload: &'input [u8],
        authorities: OptimizerResetAuthorityValues<'input>,
    ) -> Self {
        Self {
            engine_id: authorities.engine_id,
            parameter_source,
            current,
            configuration_identity: authorities.configuration_identity,
            configuration_sha256: authorities.configuration_sha256,
            current_parameter_generation_id: authorities.current_parameter_generation_id,
            initialization_record: authorities.initialization_record,
            selected_coordinates,
            generation_ledger_payload,
            generation_ledger_sha256: authorities.generation_ledger_sha256,
            action_identity_sha256: authorities.action_identity_sha256,
            policy_identity_sha256: authorities.policy_identity_sha256,
            neuron_reset_prng_id: authorities.neuron_reset_prng_id,
        }
    }
}

/// Consumer-owned provider of exact ephemeral reset weights.
pub trait OptimizerResetMaterialProvider {
    /// Materializes one complete request without receiving writable optimizer state.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal before any staged parameter candidate is adopted.
    fn materialize(
        &self,
        request: &OptimizerResetMaterialRequest,
    ) -> Result<OptimizerResetMaterialResult, OptimizerResetError>;
}

/// One immutable all-or-nothing reset candidate for later runner validation and adoption.
pub struct OptimizerResetCandidate {
    pub(super) parameter_source: Box<dyn OptimizerParameterSource>,
    pub(super) state_and_ledger: OptimizerStateAndLedger,
    pub(super) generation_ledger_payload: Vec<u8>,
    pub(super) generation_ledger_sha256: String,
    pub(super) event: OptimizerResetEvent,
    pub(super) event_payload: Vec<u8>,
    pub(super) event_sha256: String,
}

impl OptimizerResetCandidate {
    /// Consumes the staged parameter source, optimizer state, and exact reset event.
    pub fn into_parts(
        self,
    ) -> (
        Box<dyn OptimizerParameterSource>,
        OptimizerStateAndLedger,
        Vec<u8>,
    ) {
        (
            self.parameter_source,
            self.state_and_ledger,
            self.event_payload,
        )
    }

    /// Returns the privately staged next parameter generation.
    #[must_use]
    pub fn parameter_source(&self) -> &dyn OptimizerParameterSource {
        self.parameter_source.as_ref()
    }

    /// Returns the bound next optimizer state and reset-continuity ledger.
    #[must_use]
    pub const fn state_and_ledger(&self) -> &OptimizerStateAndLedger {
        &self.state_and_ledger
    }

    /// Returns exact canonical next-ledger bytes.
    #[must_use]
    pub fn generation_ledger_payload(&self) -> &[u8] {
        &self.generation_ledger_payload
    }

    /// Returns the lowercase SHA-256 identity of next-ledger bytes.
    #[must_use]
    pub fn generation_ledger_sha256(&self) -> &str {
        &self.generation_ledger_sha256
    }

    /// Returns the complete reset event.
    #[must_use]
    pub const fn event(&self) -> &OptimizerResetEvent {
        &self.event
    }

    /// Returns exact canonical event bytes.
    #[must_use]
    pub fn event_payload(&self) -> &[u8] {
        &self.event_payload
    }

    /// Returns the lowercase SHA-256 identity of event bytes.
    #[must_use]
    pub fn event_sha256(&self) -> &str {
        &self.event_sha256
    }
}
