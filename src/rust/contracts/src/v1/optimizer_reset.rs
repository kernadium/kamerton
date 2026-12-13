//! Backend-free reset transaction representations and their exact byte contracts.

use core::fmt;

mod event;
mod event_encoding;
mod event_parsing;
mod material_result;
mod selection_leaf;
pub use event_encoding::{encode_optimizer_reset_event, encode_optimizer_reset_event_values};
pub use event_parsing::{ParsedOptimizerResetEvent, parse_optimizer_reset_event};
pub use material_result::{
    OptimizerResetMaterialResult, authenticate_optimizer_reset_material_result,
};
pub use selection_leaf::{ResetSelectionDecodeError, decode_reset_coordinates};
mod material;
#[cfg(test)]
mod when_optimizer_reset_event_is_parsed_tests;

pub use event::{
    OptimizerResetEvent, OptimizerResetEventSlice, OptimizerResetEventValues,
    optimizer_reset_slice_sha256,
};
pub use material::{
    OptimizerResetMaterialAuthority, OptimizerResetMaterialRequest, OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis, OptimizerResetTensorMaterial, decode_optimizer_reset_tensor_material,
};

/// Frozen configuration contract identity accepted by reset material providers.
pub const OPTIMIZER_RESET_CONFIGURATION_IDENTITY: &str = "kamerton:configuration:1.0";
/// Frozen reset material provider contract identity accepted for authenticated slices.
pub const OPTIMIZER_RESET_MATERIAL_PROVIDER_IDENTITY: &str = "kamerton:reset-material-provider:1.0";
/// Frozen PRNG-001 route accepted for authenticated neuron reset weight slices.
pub const OPTIMIZER_RESET_MATERIAL_ROUTE_IDENTITY: &str =
    "kamerton:prng:neuron-reset-weight-slices:1";
/// Strong GRAPH-001 coordinate for one gated intermediate member.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct OptimizerResetCoordinate {
    block_number: u64,
    intermediate_index: u64,
}

impl OptimizerResetCoordinate {
    /// Creates one coordinate. Engine-owned plan authentication supplies its exclusive bounds.
    #[must_use]
    pub const fn new(block_number: u64, intermediate_index: u64) -> Self {
        Self {
            block_number,
            intermediate_index,
        }
    }

    /// Returns the zero-based residual-block number.
    #[must_use]
    pub const fn block_number(self) -> u64 {
        self.block_number
    }

    /// Returns the zero-based gated-intermediate index.
    #[must_use]
    pub const fn intermediate_index(self) -> u64 {
        self.intermediate_index
    }
}

/// Optimizer-derived reset-material address for one selected coordinate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerResetSelection {
    coordinate: OptimizerResetCoordinate,
    update_cohort_ordinal: u64,
    neuron_reset_generation: u32,
}

impl OptimizerResetSelection {
    /// Captures an engine-authenticated coordinate, cohort, and generation.
    #[must_use]
    pub const fn new(
        coordinate: OptimizerResetCoordinate,
        update_cohort_ordinal: u64,
        neuron_reset_generation: u32,
    ) -> Self {
        Self {
            coordinate,
            update_cohort_ordinal,
            neuron_reset_generation,
        }
    }

    /// Returns the selected GRAPH-001 coordinate.
    #[must_use]
    pub const fn coordinate(&self) -> OptimizerResetCoordinate {
        self.coordinate
    }

    /// Returns its exact OPT-AGE-001 update-cohort ordinal.
    #[must_use]
    pub const fn update_cohort_ordinal(&self) -> u64 {
        self.update_cohort_ordinal
    }

    /// Returns its positive PRNG-001 reset generation.
    #[must_use]
    pub const fn neuron_reset_generation(&self) -> u32 {
        self.neuron_reset_generation
    }
}

/// External identities and semantic law authenticated for one reset action.
#[derive(Clone, Copy, Debug)]
pub struct OptimizerResetAuthorityValues<'identity> {
    /// Frozen configuration contract identity.
    pub configuration_identity: &'identity str,
    /// Canonical admitted-configuration payload identity.
    pub configuration_sha256: &'identity str,
    /// Current authenticated parameter-generation identity.
    pub current_parameter_generation_id: &'identity str,
    /// Exact lowercase fixed-width hexadecimal parameter seed.
    pub parameter_seed_identity: &'identity str,
    /// Canonical current neuron-reset-ledger identity.
    pub generation_ledger_sha256: &'identity str,
    /// Initialization event that roots reset continuity.
    pub initialization_event_identity_sha256: &'identity str,
    /// Authenticated explicit reset-action identity.
    pub action_identity_sha256: &'identity str,
    /// Optional authenticated external reset-policy identity.
    pub policy_identity_sha256: Option<&'identity str>,
    /// Explicit neuron reset semantic law, not a rule-file fingerprint.
    pub neuron_reset_prng_id: &'identity str,
}

/// One refusal produced while authenticating or encoding backend-free reset representations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerResetRepresentationError {
    /// One authority field is outside its exact closed representation.
    InvalidAuthority(&'static str),
    /// Material metadata, bytes, or finite values disagree with their binding.
    InvalidMaterial(&'static str),
    /// Checked byte or element extent arithmetic overflowed.
    ExtentUnrepresentable,
    /// Complete private output allocation failed.
    AllocationFailed,
}

impl fmt::Display for OptimizerResetRepresentationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAuthority(role) => write!(formatter, "invalid reset authority: {role}"),
            Self::InvalidMaterial(role) => write!(formatter, "invalid reset material: {role}"),
            Self::ExtentUnrepresentable => {
                formatter.write_str("reset extent is not representable on this target")
            }
            Self::AllocationFailed => formatter.write_str("reset representation allocation failed"),
        }
    }
}

impl std::error::Error for OptimizerResetRepresentationError {}
