//! Shared resident optimizer layout, naming, and cohort-ordinal mapping helpers.

use core::fmt;

use kamerton_configuration::{
    GraphParameterRole, ModelConfiguration, OptimizerVariant, ParameterKind,
    ParameterShapeDescriptor,
};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_dtypes::{
    BLOCKWISE_Q8_BLOCK_SIZE as DTYPES_BLOCKWISE_Q8_BLOCK_SIZE, BlockwiseQ8MomentKind,
};

use super::OptimizerStateTensorDescriptor;

/// Fixed tensor-local quantization block size for blockwise-q8 optimizer moments.
pub const BLOCKWISE_Q8_BLOCK_SIZE: u64 = DTYPES_BLOCKWISE_Q8_BLOCK_SIZE as u64;
const BLOCKWISE_Q8_ELEMENT_THRESHOLD: u64 = 4096;

/// Canonical TensorPack record name for the first-moment cohort age product vector.
pub const FIRST_BETA_PRODUCT: &str = "optimizer_state.first_beta_product";
/// Canonical TensorPack record name for the second-moment cohort age product vector.
pub const SECOND_BETA_PRODUCT: &str = "optimizer_state.second_beta_product";
/// Canonical TensorPack record name for the scalar optimizer update-count receipt.
pub const UPDATE_COUNT: &str = "optimizer_state.update_count";

/// Refusal reported when layout derivation, naming, or cohort mapping cannot be formed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidentLayoutError {
    /// A checked count, index, or extent cannot be represented on this target.
    ExtentUnrepresentable,
    /// A descriptor, block ordinal, or coordinate disagrees with the model layout.
    ParameterPlanMismatch,
    /// Complete host layout string storage could not be reserved.
    AllocationFailed,
}

impl fmt::Display for ResidentLayoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ExtentUnrepresentable => "resident optimizer layout extent is not representable",
            Self::ParameterPlanMismatch => {
                "resident optimizer layout disagrees with the configuration-owned plan"
            }
            Self::AllocationFailed => "resident optimizer layout allocation failed",
        })
    }
}

impl std::error::Error for ResidentLayoutError {}

/// Canonical OPT-STATE-001 storage eligibility for one parameter descriptor under a variant.
#[must_use]
pub fn uses_blockwise_q8(variant: OptimizerVariant, parameter: &ParameterShapeDescriptor) -> bool {
    variant == OptimizerVariant::HybridBlockwiseAdamW8Bit
        && parameter.kind() == ParameterKind::MatrixWeight
        && parameter.shape().element_count() >= BLOCKWISE_Q8_ELEMENT_THRESHOLD
}

/// Returns whether `descriptor` receives decoupled weight decay under OPT-STATE-001.
#[must_use]
pub const fn uses_weight_decay(descriptor: &ParameterShapeDescriptor) -> bool {
    !matches!(
        descriptor.graph_role(),
        GraphParameterRole::OutputProjectionBias
    )
}

/// Number of blockwise-q8 scale blocks required for `element_count` parameter elements.
#[must_use]
pub const fn scale_count(element_count: u64) -> u64 {
    element_count.div_ceil(BLOCKWISE_Q8_BLOCK_SIZE)
}

/// Canonical tensor-name suffix for one optimizer moment role.
#[must_use]
pub const fn moment_suffix(kind: BlockwiseQ8MomentKind) -> &'static str {
    match kind {
        BlockwiseQ8MomentKind::First => ".first_moment",
        BlockwiseQ8MomentKind::Second => ".second_moment",
    }
}

/// Concatenates one canonical tensor name prefix and suffix with checked capacity.
///
/// # Errors
///
/// Refuses length overflow or host string reservation failure.
pub fn joined_name(base: &str, suffix: &str) -> Result<String, ResidentLayoutError> {
    let capacity = base
        .len()
        .checked_add(suffix.len())
        .ok_or(ResidentLayoutError::ExtentUnrepresentable)?;
    let mut result = String::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_error| ResidentLayoutError::AllocationFailed)?;
    result.push_str(base);
    result.push_str(suffix);
    Ok(result)
}

/// Derived descriptors for both resident tensors of one OPT-STATE-001 blockwise-q8 moment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlockwiseQ8MomentLayout {
    moment_kind: BlockwiseQ8MomentKind,
    moment_code: OptimizerStateTensorDescriptor,
    moment_scale: OptimizerStateTensorDescriptor,
}

impl BlockwiseQ8MomentLayout {
    /// Builds canonical code and scale tensor descriptors for one matrix-weight moment.
    ///
    /// # Errors
    ///
    /// Refuses unrepresentable scale extents or host string reservation failure.
    pub fn new(
        parameter: &ParameterShapeDescriptor,
        moment_kind: BlockwiseQ8MomentKind,
    ) -> Result<Self, ResidentLayoutError> {
        let prefix = joined_name(parameter.canonical_name(), moment_suffix(moment_kind))?;
        let scale_shape = TensorShape::new(&[scale_count(parameter.shape().element_count())])
            .map_err(|_error| ResidentLayoutError::ExtentUnrepresentable)?;
        Ok(Self {
            moment_kind,
            moment_code: OptimizerStateTensorDescriptor::new(
                joined_name(&prefix, ".moment_code")?,
                parameter.shape().clone(),
                ElementDataType::Unsigned8,
            ),
            moment_scale: OptimizerStateTensorDescriptor::new(
                joined_name(&prefix, ".moment_scale")?,
                scale_shape,
                ElementDataType::Binary32,
            ),
        })
    }

    /// Returns the signed-first or unsigned-second codebook moment role.
    #[must_use]
    pub const fn moment_kind(&self) -> BlockwiseQ8MomentKind {
        self.moment_kind
    }

    /// Returns the semantic descriptor for the unsigned-8 quantized code tensor.
    #[must_use]
    pub const fn moment_code(&self) -> &OptimizerStateTensorDescriptor {
        &self.moment_code
    }

    /// Returns the semantic descriptor for the per-block binary32 scale tensor.
    #[must_use]
    pub const fn moment_scale(&self) -> &OptimizerStateTensorDescriptor {
        &self.moment_scale
    }
}

/// Complete dimensions mapping every parameter element and reset slice to OPT-AGE-001 cohorts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CohortLayout {
    pub(crate) block_count: u64,
    pub(crate) cohort_count: u64,
    input_width: u64,
    pub(crate) intermediate_width: u64,
    model_width: u64,
}

impl CohortLayout {
    pub(crate) fn from_widths(
        block_count: u64,
        input_width: u64,
        intermediate_width: u64,
        model_width: u64,
        output_width: u64,
    ) -> Result<Self, ResidentLayoutError> {
        let cohort_count = model_width
            .checked_mul(2)
            .and_then(|base| {
                model_width
                    .checked_add(intermediate_width)
                    .and_then(|per_block| per_block.checked_mul(block_count))
                    .and_then(|blocks| base.checked_add(blocks))
            })
            .and_then(|count| count.checked_add(output_width))
            .ok_or(ResidentLayoutError::ExtentUnrepresentable)?;
        Ok(Self {
            block_count,
            cohort_count,
            input_width,
            intermediate_width,
            model_width,
        })
    }

    /// Derives the complete cohort layout from the validated model configuration.
    ///
    /// # Errors
    ///
    /// Refuses negative dimensions or cohort counts exceeding `u64`.
    pub fn derive_from_model(model: &ModelConfiguration) -> Result<Self, ResidentLayoutError> {
        Self::from_widths(
            dimension(model.block_count())?,
            dimension(model.input_width())?,
            dimension(model.intermediate_width())?,
            dimension(model.model_width())?,
            dimension(model.output_width())?,
        )
    }

    /// Returns the total number of distinct OPT-AGE-001 update cohorts.
    #[must_use]
    pub const fn cohort_count(self) -> u64 {
        self.cohort_count
    }

    /// Maps one validated intermediate neuron coordinate to its update cohort ordinal.
    ///
    /// # Errors
    ///
    /// Refuses out-of-range block or intermediate ordinals or checked arithmetic overflow.
    pub fn intermediate_cohort_ordinal(
        self,
        block_number: u64,
        intermediate_index: u64,
    ) -> Result<u64, ResidentLayoutError> {
        if intermediate_index >= self.intermediate_width {
            return Err(ResidentLayoutError::ParameterPlanMismatch);
        }
        checked_add(
            checked_add(self.block_base(block_number)?, self.model_width)?,
            intermediate_index,
        )
    }

    /// Maps one parameter element ordinal to its unique OPT-AGE-001 update cohort ordinal.
    ///
    /// # Errors
    ///
    /// Refuses out-of-bounds element ordinals, mismatched block indices, or arithmetic overflow.
    pub fn cohort_ordinal(
        self,
        descriptor: &ParameterShapeDescriptor,
        element_number: u64,
    ) -> Result<u64, ResidentLayoutError> {
        if element_number >= descriptor.shape().element_count() {
            return Err(ResidentLayoutError::ParameterPlanMismatch);
        }
        let blocks_end = self.blocks_end()?;
        let output_base = checked_add(self.model_width, blocks_end)?;
        let block_base = descriptor
            .block_ordinal()
            .map(|block_number| self.block_base(block_number))
            .transpose()?
            .unwrap_or(0);
        match descriptor.graph_role() {
            GraphParameterRole::InputProjectionWeight => Ok(element_number / self.input_width),
            GraphParameterRole::BlockNormalizationScale => checked_add(block_base, element_number),
            GraphParameterRole::BlockUpProjectionWeight
            | GraphParameterRole::BlockGateProjectionWeight => checked_add(
                checked_add(block_base, self.model_width)?,
                element_number / self.model_width,
            ),
            GraphParameterRole::BlockDownProjectionWeight => checked_add(
                checked_add(block_base, self.model_width)?,
                element_number % self.intermediate_width,
            ),
            GraphParameterRole::FinalNormalizationScale => checked_add(blocks_end, element_number),
            GraphParameterRole::OutputProjectionWeight => {
                checked_add(output_base, element_number / self.model_width)
            }
            GraphParameterRole::OutputProjectionBias => checked_add(output_base, element_number),
        }
    }

    fn block_base(self, block_number: u64) -> Result<u64, ResidentLayoutError> {
        if block_number >= self.block_count {
            return Err(ResidentLayoutError::ParameterPlanMismatch);
        }
        let stride = checked_add(self.model_width, self.intermediate_width)?;
        let offset = block_number
            .checked_mul(stride)
            .ok_or(ResidentLayoutError::ExtentUnrepresentable)?;
        checked_add(self.model_width, offset)
    }

    fn blocks_end(self) -> Result<u64, ResidentLayoutError> {
        let stride = checked_add(self.model_width, self.intermediate_width)?;
        let blocks = self
            .block_count
            .checked_mul(stride)
            .ok_or(ResidentLayoutError::ExtentUnrepresentable)?;
        checked_add(blocks, self.model_width)
    }
}

/// Derives the complete OPT-AGE-001 update cohort count directly from a model configuration.
///
/// # Errors
///
/// Refuses negative model dimensions or cohort counts exceeding `u64`.
pub fn cohort_count(model: &ModelConfiguration) -> Result<u64, ResidentLayoutError> {
    CohortLayout::derive_from_model(model).map(CohortLayout::cohort_count)
}

fn dimension(value: i32) -> Result<u64, ResidentLayoutError> {
    u64::try_from(value).map_err(|_error| ResidentLayoutError::ExtentUnrepresentable)
}

fn checked_add(left: u64, right: u64) -> Result<u64, ResidentLayoutError> {
    left.checked_add(right)
        .ok_or(ResidentLayoutError::ExtentUnrepresentable)
}
