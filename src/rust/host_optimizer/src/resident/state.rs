//! Shared resident optimizer-state containers parameterized by consumer allocation type.

use kamerton_configuration::{OptimizerVariant, ParameterShapeDescriptor};
use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::{BLOCKWISE_Q8_BLOCK_SIZE, OptimizerStateTensorDescriptor};

/// Closed between-step moment storage representations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerMomentStorageKind {
    /// One binary32 value per logical parameter element.
    Binary32,
    /// One eight-bit code per element and one binary32 scale per tensor-local block.
    BlockwiseQ8,
}

/// One initialized resident state tensor and its backend-neutral semantic descriptor.
#[derive(Debug)]
pub struct OptimizerStateTensor<Allocation> {
    descriptor: OptimizerStateTensorDescriptor,
    allocation: Allocation,
}

impl<Allocation> OptimizerStateTensor<Allocation> {
    /// Wraps an already-initialized allocation together with its exact semantic descriptor.
    #[must_use]
    pub const fn new(descriptor: OptimizerStateTensorDescriptor, allocation: Allocation) -> Self {
        Self {
            descriptor,
            allocation,
        }
    }

    /// Returns the exact state-record descriptor.
    #[must_use]
    pub const fn descriptor(&self) -> &OptimizerStateTensorDescriptor {
        &self.descriptor
    }

    /// Returns an immutable borrow of the provider-owned allocation.
    #[must_use]
    pub const fn allocation(&self) -> &Allocation {
        &self.allocation
    }
}

/// One typed resident OPT-STATE-001 blockwise-q8 moment representation.
#[derive(Debug)]
pub struct OptimizerBlockwiseQ8MomentState<Allocation> {
    moment_kind: BlockwiseQ8MomentKind,
    moment_code: OptimizerStateTensor<Allocation>,
    moment_scale: OptimizerStateTensor<Allocation>,
}

impl<Allocation> OptimizerBlockwiseQ8MomentState<Allocation> {
    /// Wraps authenticated code and scale allocations for one blockwise-q8 moment role.
    #[must_use]
    pub const fn new(
        moment_kind: BlockwiseQ8MomentKind,
        moment_code: OptimizerStateTensor<Allocation>,
        moment_scale: OptimizerStateTensor<Allocation>,
    ) -> Self {
        Self {
            moment_kind,
            moment_code,
            moment_scale,
        }
    }

    /// Returns the signed-first or unsigned-second codebook role.
    #[must_use]
    pub const fn moment_kind(&self) -> BlockwiseQ8MomentKind {
        self.moment_kind
    }

    /// Returns the fixed tensor-local block size.
    #[must_use]
    pub const fn block_size(&self) -> u64 {
        BLOCKWISE_Q8_BLOCK_SIZE
    }

    /// Returns the protected codebook payload identity for this role.
    #[must_use]
    pub const fn codebook_payload_sha256(&self) -> &'static str {
        self.moment_kind.codebook_payload_sha256()
    }

    /// Returns the unsigned-byte code tensor in the parameter's logical shape.
    #[must_use]
    pub const fn moment_code(&self) -> &OptimizerStateTensor<Allocation> {
        &self.moment_code
    }

    /// Returns the binary32 scale vector with `ceil(element_count / 256)` entries.
    #[must_use]
    pub const fn moment_scale(&self) -> &OptimizerStateTensor<Allocation> {
        &self.moment_scale
    }
}

/// One closed resident moment representation.
#[derive(Debug)]
pub enum OptimizerMomentState<Allocation> {
    /// Full-width binary32 state.
    Binary32(OptimizerStateTensor<Allocation>),
    /// Dynamic blockwise-q8 state with separate code and scale allocations.
    BlockwiseQ8(OptimizerBlockwiseQ8MomentState<Allocation>),
}

impl<Allocation> OptimizerMomentState<Allocation> {
    /// Returns the closed storage representation.
    #[must_use]
    pub const fn storage_kind(&self) -> OptimizerMomentStorageKind {
        match self {
            Self::Binary32(_) => OptimizerMomentStorageKind::Binary32,
            Self::BlockwiseQ8(_) => OptimizerMomentStorageKind::BlockwiseQ8,
        }
    }

    /// Returns the resident binary32 tensor only for full-width storage.
    #[must_use]
    pub const fn binary32(&self) -> Option<&OptimizerStateTensor<Allocation>> {
        match self {
            Self::Binary32(tensor) => Some(tensor),
            Self::BlockwiseQ8(_) => None,
        }
    }

    /// Returns typed q8 code and scale state only for blockwise storage.
    #[must_use]
    pub const fn blockwise_q8(&self) -> Option<&OptimizerBlockwiseQ8MomentState<Allocation>> {
        match self {
            Self::BlockwiseQ8(state) => Some(state),
            Self::Binary32(_) => None,
        }
    }
}

/// Complete first- and second-moment allocations for one canonical parameter.
#[derive(Debug)]
pub struct OptimizerParameterMomentState<Allocation> {
    parameter_descriptor: ParameterShapeDescriptor,
    first_moment: OptimizerMomentState<Allocation>,
    second_moment: OptimizerMomentState<Allocation>,
}

impl<Allocation> OptimizerParameterMomentState<Allocation> {
    /// Wraps first- and second-moment allocations for one GRAPH-001 parameter descriptor.
    #[must_use]
    pub const fn new(
        parameter_descriptor: ParameterShapeDescriptor,
        first_moment: OptimizerMomentState<Allocation>,
        second_moment: OptimizerMomentState<Allocation>,
    ) -> Self {
        Self {
            parameter_descriptor,
            first_moment,
            second_moment,
        }
    }

    /// Returns the exact GRAPH-001 parameter descriptor.
    #[must_use]
    pub const fn parameter_descriptor(&self) -> &ParameterShapeDescriptor {
        &self.parameter_descriptor
    }

    /// Returns the fresh first-moment representation.
    #[must_use]
    pub const fn first_moment(&self) -> &OptimizerMomentState<Allocation> {
        &self.first_moment
    }

    /// Returns the fresh second-moment representation.
    #[must_use]
    pub const fn second_moment(&self) -> &OptimizerMomentState<Allocation> {
        &self.second_moment
    }
}

/// Complete dense OPT-AGE-001 resident tensors and cohort extent.
#[derive(Debug)]
pub struct ResidentCohortAgeState<Allocation> {
    cohort_count: u64,
    first_beta_product: OptimizerStateTensor<Allocation>,
    second_beta_product: OptimizerStateTensor<Allocation>,
    update_count: OptimizerStateTensor<Allocation>,
}

impl<Allocation> ResidentCohortAgeState<Allocation> {
    /// Wraps authenticated beta-product and update-count resident tensors.
    #[must_use]
    pub const fn new(
        cohort_count: u64,
        first_beta_product: OptimizerStateTensor<Allocation>,
        second_beta_product: OptimizerStateTensor<Allocation>,
        update_count: OptimizerStateTensor<Allocation>,
    ) -> Self {
        Self {
            cohort_count,
            first_beta_product,
            second_beta_product,
            update_count,
        }
    }

    /// Returns `C = 2*D + L*(D+F) + O`.
    #[must_use]
    pub const fn cohort_count(&self) -> u64 {
        self.cohort_count
    }

    /// Returns the dense fresh first-beta product tensor.
    #[must_use]
    pub const fn first_beta_product(&self) -> &OptimizerStateTensor<Allocation> {
        &self.first_beta_product
    }

    /// Returns the dense fresh second-beta product tensor.
    #[must_use]
    pub const fn second_beta_product(&self) -> &OptimizerStateTensor<Allocation> {
        &self.second_beta_product
    }

    /// Returns the rank-zero root update-count tensor.
    #[must_use]
    pub const fn update_count(&self) -> &OptimizerStateTensor<Allocation> {
        &self.update_count
    }
}

/// Complete core optimizer-owned state bound to one variant, cohort ages, and generation.
#[derive(Debug)]
pub struct ResidentOptimizerState<Allocation, AgeState = ResidentCohortAgeState<Allocation>> {
    optimizer_variant: OptimizerVariant,
    parameter_states: Box<[OptimizerParameterMomentState<Allocation>]>,
    cohort_ages: AgeState,
    parameter_generation_id: String,
}

impl<Allocation, AgeState> ResidentOptimizerState<Allocation, AgeState> {
    /// Wraps authenticated parameter-moment states, cohort ages, and parameter generation.
    #[must_use]
    pub const fn new(
        optimizer_variant: OptimizerVariant,
        parameter_states: Box<[OptimizerParameterMomentState<Allocation>]>,
        cohort_ages: AgeState,
        parameter_generation_id: String,
    ) -> Self {
        Self {
            optimizer_variant,
            parameter_states,
            cohort_ages,
            parameter_generation_id,
        }
    }

    /// Returns the exact authenticated optimizer variant.
    #[must_use]
    pub const fn optimizer_variant(&self) -> OptimizerVariant {
        self.optimizer_variant
    }

    /// Returns all moment pairs in canonical GRAPH-001 parameter order.
    #[must_use]
    pub fn parameter_states(&self) -> &[OptimizerParameterMomentState<Allocation>] {
        &self.parameter_states
    }

    /// Returns complete dense cohort-age state.
    #[must_use]
    pub const fn cohort_ages(&self) -> &AgeState {
        &self.cohort_ages
    }

    /// Returns the exact source parameter-generation identity.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }
}
