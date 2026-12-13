//! Configuration-owned canonical GRAPH-001 parameter inventory and matrix ordinals.

use kamerton_contracts::v1::{TensorShape, TensorShapeError};

use super::{ConfigurationError, ModelConfiguration};

const DESCRIPTORS_PER_BLOCK: u64 = 4;
const MATRICES_PER_BLOCK: u64 = 3;

const fn map_tensor_shape_error(error: TensorShapeError) -> ConfigurationError {
    match error {
        TensorShapeError::RankTooLarge { .. } | TensorShapeError::ZeroDimension { .. } => {
            ConfigurationError::Semantic(
                "parameter shape is outside the closed rank and dimension domain",
            )
        }
        TensorShapeError::ElementCountOverflow => {
            ConfigurationError::Semantic("parameter shape element count overflows u64")
        }
    }
}

/// Closed storage kind for a GRAPH-001 parameter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParameterKind {
    /// A randomly initialized rank-two weight matrix.
    MatrixWeight,
    /// A rank-one normalization scale initialized to exact one.
    NormalizationScale,
    /// A rank-one bias initialized to exact positive zero.
    Bias,
}

/// Closed semantic role for a GRAPH-001 parameter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphParameterRole {
    /// Input projection matrix.
    InputProjectionWeight,
    /// Per-block normalization scale.
    BlockNormalizationScale,
    /// Per-block up-projection matrix.
    BlockUpProjectionWeight,
    /// Per-block gate-projection matrix.
    BlockGateProjectionWeight,
    /// Per-block down-projection matrix.
    BlockDownProjectionWeight,
    /// Final normalization scale.
    FinalNormalizationScale,
    /// Output projection matrix.
    OutputProjectionWeight,
    /// Optional output projection bias.
    OutputProjectionBias,
}

/// One immutable parameter name, shape, kind, role, and optional block ordinal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParameterShapeDescriptor {
    canonical_name: String,
    shape: TensorShape,
    kind: ParameterKind,
    graph_role: GraphParameterRole,
    block_ordinal: Option<u64>,
}

impl ParameterShapeDescriptor {
    /// Returns the exact canonical GRAPH-001 parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    /// Returns the immutable owned shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the closed parameter storage kind.
    #[must_use]
    pub const fn kind(&self) -> ParameterKind {
        self.kind
    }

    /// Returns the closed graph role.
    #[must_use]
    pub const fn graph_role(&self) -> GraphParameterRole {
        self.graph_role
    }

    /// Returns the zero-based block ordinal only for a per-block role.
    #[must_use]
    pub const fn block_ordinal(&self) -> Option<u64> {
        self.block_ordinal
    }
}

/// O(1)-memory canonical parameter plan derived only from validated model configuration.
#[derive(Clone, Copy, Debug)]
pub struct ParameterShapePlan {
    model: ModelConfiguration,
}

impl ParameterShapePlan {
    /// Captures the validated model value that owns this plan.
    #[must_use]
    pub const fn new(model: &ModelConfiguration) -> Self {
        Self { model: *model }
    }

    /// Returns the validated model owning every descriptor in this plan.
    #[must_use]
    pub const fn model_configuration(&self) -> &ModelConfiguration {
        &self.model
    }

    /// Returns the complete parameter descriptor count.
    #[must_use]
    pub fn parameter_count(&self) -> u64 {
        DESCRIPTORS_PER_BLOCK * self.block_count() + 3 + u64::from(self.model.output_bias())
    }

    /// Returns the random matrix count and therefore the exclusive ordinal bound.
    #[must_use]
    pub fn matrix_count(&self) -> u64 {
        MATRICES_PER_BLOCK * self.block_count() + 2
    }

    /// Materializes one descriptor in canonical parameter order.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError`] when `parameter_index` is outside this plan.
    pub fn descriptor(
        &self,
        parameter_index: u64,
    ) -> Result<ParameterShapeDescriptor, ConfigurationError> {
        if parameter_index >= self.parameter_count() {
            return Err(ConfigurationError::Semantic(
                "parameter index is outside the configuration-owned plan",
            ));
        }
        if parameter_index == 0 {
            return self.fixed_descriptor(GraphParameterRole::InputProjectionWeight);
        }
        let block_region_end = 1 + DESCRIPTORS_PER_BLOCK * self.block_count();
        if parameter_index < block_region_end {
            let relative = parameter_index - 1;
            return self.block_descriptor(
                relative / DESCRIPTORS_PER_BLOCK,
                relative % DESCRIPTORS_PER_BLOCK,
            );
        }
        let role = match parameter_index - block_region_end {
            0 => GraphParameterRole::FinalNormalizationScale,
            1 => GraphParameterRole::OutputProjectionWeight,
            _ => GraphParameterRole::OutputProjectionBias,
        };
        self.fixed_descriptor(role)
    }

    /// Materializes one random matrix descriptor in canonical ordinal order.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError`] when `matrix_ordinal` is outside this plan.
    pub fn matrix_descriptor(
        &self,
        matrix_ordinal: u64,
    ) -> Result<ParameterShapeDescriptor, ConfigurationError> {
        if matrix_ordinal >= self.matrix_count() {
            return Err(ConfigurationError::Semantic(
                "matrix ordinal is outside the configuration-owned plan",
            ));
        }
        if matrix_ordinal == 0 {
            return self.descriptor(0);
        }
        let block_matrix_count = MATRICES_PER_BLOCK * self.block_count();
        if matrix_ordinal <= block_matrix_count {
            let relative = matrix_ordinal - 1;
            let parameter_index = 2
                + DESCRIPTORS_PER_BLOCK * (relative / MATRICES_PER_BLOCK)
                + relative % MATRICES_PER_BLOCK;
            return self.descriptor(parameter_index);
        }
        self.descriptor(2 + DESCRIPTORS_PER_BLOCK * self.block_count())
    }

    /// Recovers an ordinal only when a descriptor exactly belongs to this matrix plan.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigurationError`] for constants, foreign descriptors, or mismatched shapes.
    pub fn matrix_ordinal(
        &self,
        descriptor: &ParameterShapeDescriptor,
    ) -> Result<u64, ConfigurationError> {
        let ordinal = self.expected_matrix_ordinal(descriptor)?;
        if self.matrix_descriptor(ordinal)? != *descriptor {
            return Err(ConfigurationError::Semantic(
                "descriptor does not belong to the configuration-owned matrix plan",
            ));
        }
        Ok(ordinal)
    }

    fn expected_matrix_ordinal(
        &self,
        descriptor: &ParameterShapeDescriptor,
    ) -> Result<u64, ConfigurationError> {
        let block = descriptor.block_ordinal.unwrap_or(0);
        match descriptor.graph_role {
            GraphParameterRole::InputProjectionWeight => Ok(0),
            GraphParameterRole::BlockUpProjectionWeight => Ok(1 + MATRICES_PER_BLOCK * block),
            GraphParameterRole::BlockGateProjectionWeight => Ok(2 + MATRICES_PER_BLOCK * block),
            GraphParameterRole::BlockDownProjectionWeight => Ok(3 + MATRICES_PER_BLOCK * block),
            GraphParameterRole::OutputProjectionWeight => Ok(self.matrix_count() - 1),
            GraphParameterRole::BlockNormalizationScale
            | GraphParameterRole::FinalNormalizationScale
            | GraphParameterRole::OutputProjectionBias => Err(ConfigurationError::Semantic(
                "parameter descriptor is not a random matrix",
            )),
        }
    }

    fn block_descriptor(
        &self,
        block: u64,
        within_block: u64,
    ) -> Result<ParameterShapeDescriptor, ConfigurationError> {
        let role = match within_block {
            0 => GraphParameterRole::BlockNormalizationScale,
            1 => GraphParameterRole::BlockUpProjectionWeight,
            2 => GraphParameterRole::BlockGateProjectionWeight,
            _ => GraphParameterRole::BlockDownProjectionWeight,
        };
        self.build_descriptor(role, Some(block))
    }

    fn fixed_descriptor(
        &self,
        role: GraphParameterRole,
    ) -> Result<ParameterShapeDescriptor, ConfigurationError> {
        self.build_descriptor(role, None)
    }

    fn build_descriptor(
        &self,
        role: GraphParameterRole,
        block: Option<u64>,
    ) -> Result<ParameterShapeDescriptor, ConfigurationError> {
        let (canonical_name, dimensions, kind) = self.descriptor_fields(role, block)?;
        Ok(ParameterShapeDescriptor {
            canonical_name,
            shape: TensorShape::new(&dimensions).map_err(map_tensor_shape_error)?,
            kind,
            graph_role: role,
            block_ordinal: block,
        })
    }

    fn descriptor_fields(
        &self,
        role: GraphParameterRole,
        block: Option<u64>,
    ) -> Result<(String, Vec<u64>, ParameterKind), ConfigurationError> {
        let input = self.model.input_width() as u64;
        let model = self.model.model_width() as u64;
        let intermediate = self.model.intermediate_width() as u64;
        let output = self.model.output_width() as u64;
        let fields = match role {
            GraphParameterRole::InputProjectionWeight => {
                matrix("input_projection.weight", model, input)
            }
            GraphParameterRole::BlockNormalizationScale => constant(
                block_name(block, "normalization_scale")?,
                model,
                ParameterKind::NormalizationScale,
            ),
            GraphParameterRole::BlockUpProjectionWeight => matrix(
                block_name(block, "up_projection.weight")?,
                intermediate,
                model,
            ),
            GraphParameterRole::BlockGateProjectionWeight => matrix(
                block_name(block, "gate_projection.weight")?,
                intermediate,
                model,
            ),
            GraphParameterRole::BlockDownProjectionWeight => matrix(
                block_name(block, "down_projection.weight")?,
                model,
                intermediate,
            ),
            GraphParameterRole::FinalNormalizationScale => constant(
                "final_normalization.normalization_scale",
                model,
                ParameterKind::NormalizationScale,
            ),
            GraphParameterRole::OutputProjectionWeight => {
                matrix("output_projection.weight", output, model)
            }
            GraphParameterRole::OutputProjectionBias => {
                constant("output_projection.bias", output, ParameterKind::Bias)
            }
        };
        Ok(fields)
    }

    fn block_count(&self) -> u64 {
        self.model.block_count() as u64
    }
}

/// Derives the existing configuration-owned lazy canonical parameter plan.
#[must_use]
pub const fn plan_parameter_shapes(model: &ModelConfiguration) -> ParameterShapePlan {
    ParameterShapePlan::new(model)
}

fn matrix(name: impl Into<String>, rows: u64, columns: u64) -> (String, Vec<u64>, ParameterKind) {
    (
        name.into(),
        vec![rows, columns],
        ParameterKind::MatrixWeight,
    )
}

fn constant(
    name: impl Into<String>,
    width: u64,
    kind: ParameterKind,
) -> (String, Vec<u64>, ParameterKind) {
    (name.into(), vec![width], kind)
}

fn block_name(block: Option<u64>, suffix: &str) -> Result<String, ConfigurationError> {
    let block = block.ok_or(ConfigurationError::Semantic(
        "block role requires a block ordinal",
    ))?;
    if block >= 100_000_000 {
        return Err(ConfigurationError::Semantic(
            "block ordinal is outside the eight-digit name domain",
        ));
    }
    Ok(format!("blocks.{block:08}.{suffix}"))
}

#[cfg(test)]
mod when_a_parameter_shape_plan_is_derived {
    use std::error::Error;

    use super::ParameterShapePlan;
    use crate::test_support::model_configuration;

    #[test]
    fn should_match_canonical_order_and_shapes_when_tiny_plan_is_derived()
    -> Result<(), Box<dyn Error>> {
        // Given: a biased single-block asymmetric model.
        let configuration = model_configuration(2, 3, 5, 1, 7, true)?;
        let plan = ParameterShapePlan::new(&configuration);

        // When: every complete parameter descriptor is materialized.
        let descriptors = (0..plan.parameter_count())
            .map(|index| plan.descriptor(index))
            .collect::<Result<Vec<_>, _>>()?;

        // Then: names, shapes, and inventory counts match GRAPH-001 order.
        assert_eq!(plan.parameter_count(), 8);
        assert_eq!(plan.matrix_count(), 5);
        assert_eq!(
            descriptors
                .iter()
                .map(|descriptor| descriptor.canonical_name())
                .collect::<Vec<_>>(),
            [
                "input_projection.weight",
                "blocks.00000000.normalization_scale",
                "blocks.00000000.up_projection.weight",
                "blocks.00000000.gate_projection.weight",
                "blocks.00000000.down_projection.weight",
                "final_normalization.normalization_scale",
                "output_projection.weight",
                "output_projection.bias",
            ]
        );
        assert_eq!(descriptors[0].shape().dimensions(), [3, 2]);
        assert_eq!(descriptors[2].shape().dimensions(), [5, 3]);
        assert_eq!(descriptors[4].shape().dimensions(), [3, 5]);
        assert_eq!(descriptors[6].shape().dimensions(), [7, 3]);
        Ok(())
    }
}
