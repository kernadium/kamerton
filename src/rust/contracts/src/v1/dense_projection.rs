//! Backend-free dense-projection shapes and borrowed host inputs.

use core::fmt;

use super::{TensorShape, TensorShapeError};

/// Semantic tensor roles belonging to the dense-forward operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseTensorRole {
    /// Rank-two input with shape `[batch_size, input_width]`.
    Input,
    /// Rank-two weight with shape `[output_width, input_width]`.
    Weight,
    /// Rank-one bias with shape `[output_width]`.
    Bias,
    /// Rank-two result with shape `[batch_size, output_width]`.
    Result,
}

impl DenseTensorRole {
    /// Returns the canonical GRAPH-001 tensor role identifier.
    #[must_use]
    pub const fn identifier(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Weight => "weight",
            Self::Bias => "bias",
            Self::Result => "result",
        }
    }
}

/// Failure to construct a dense shape or bind exact host storage to it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseProjectionError {
    /// One role's dimensions violate the shared tensor-shape contract.
    InvalidShape {
        /// Tensor role whose shape was rejected.
        role: DenseTensorRole,
        /// Underlying shape-contract failure.
        source: TensorShapeError,
    },
    /// A semantic element count cannot be represented on this host.
    HostElementCountOutOfRange {
        /// Tensor role whose count cannot be represented.
        role: DenseTensorRole,
        /// Contract-owned unsigned element count.
        element_count: u64,
    },
    /// Borrowed host storage does not match its semantic shape exactly.
    ElementCountMismatch {
        /// Tensor role whose storage length was rejected.
        role: DenseTensorRole,
        /// Required host element count.
        expected: usize,
        /// Observed host element count.
        actual: usize,
    },
}

impl fmt::Display for DenseProjectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape { role, source } => {
                write!(
                    formatter,
                    "dense {} shape is invalid: {source}",
                    role.identifier()
                )
            }
            Self::HostElementCountOutOfRange {
                role,
                element_count,
            } => write!(
                formatter,
                "dense {} element count {element_count} does not fit this host",
                role.identifier()
            ),
            Self::ElementCountMismatch {
                role,
                expected,
                actual,
            } => write!(
                formatter,
                "dense {} has {actual} elements; expected {expected}",
                role.identifier()
            ),
        }
    }
}

impl std::error::Error for DenseProjectionError {}

/// Immutable GRAPH-001 dense-forward shapes with `[output,input]` weight orientation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DenseProjectionShape {
    input: TensorShape,
    weight: TensorShape,
    bias: TensorShape,
    result: TensorShape,
}

impl DenseProjectionShape {
    /// Validates the four coupled dense-forward shapes from their semantic dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`DenseProjectionError`] when a dimension is zero or a derived element count
    /// exceeds the unsigned 64-bit shape domain.
    pub fn new(
        batch_size: u64,
        input_width: u64,
        output_width: u64,
    ) -> Result<Self, DenseProjectionError> {
        Ok(Self {
            input: shape(DenseTensorRole::Input, &[batch_size, input_width])?,
            weight: shape(DenseTensorRole::Weight, &[output_width, input_width])?,
            bias: shape(DenseTensorRole::Bias, &[output_width])?,
            result: shape(DenseTensorRole::Result, &[batch_size, output_width])?,
        })
    }

    /// Returns the canonical input shape.
    #[must_use]
    pub const fn input(&self) -> &TensorShape {
        &self.input
    }

    /// Returns the canonical `[output_width, input_width]` weight shape.
    #[must_use]
    pub const fn weight(&self) -> &TensorShape {
        &self.weight
    }

    /// Returns the canonical bias shape.
    #[must_use]
    pub const fn bias(&self) -> &TensorShape {
        &self.bias
    }

    /// Returns the canonical result shape.
    #[must_use]
    pub const fn result(&self) -> &TensorShape {
        &self.result
    }

    /// Returns the batch size.
    #[must_use]
    pub fn batch_size(&self) -> u64 {
        self.input.dimensions()[0]
    }

    /// Returns the input feature width.
    #[must_use]
    pub fn input_width(&self) -> u64 {
        self.input.dimensions()[1]
    }

    /// Returns the output feature width.
    #[must_use]
    pub fn output_width(&self) -> u64 {
        self.weight.dimensions()[0]
    }

    /// Converts one role's exact semantic element count to the current host width.
    ///
    /// # Errors
    ///
    /// Returns [`DenseProjectionError::HostElementCountOutOfRange`] when `usize` cannot represent
    /// the contract-owned count.
    pub fn host_element_count(&self, role: DenseTensorRole) -> Result<usize, DenseProjectionError> {
        let element_count = self.tensor(role).element_count();
        usize::try_from(element_count).map_err(|_conversion_error| {
            DenseProjectionError::HostElementCountOutOfRange {
                role,
                element_count,
            }
        })
    }

    const fn tensor(&self, role: DenseTensorRole) -> &TensorShape {
        match role {
            DenseTensorRole::Input => &self.input,
            DenseTensorRole::Weight => &self.weight,
            DenseTensorRole::Bias => &self.bias,
            DenseTensorRole::Result => &self.result,
        }
    }
}

/// Exact borrowed dense-forward host values shared by Rust-family ingress adapters.
///
/// This ephemeral parity/input boundary neither owns storage nor represents device-resident graph
/// or optimizer state. Each engine owns its transfer, residency, and state containers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseForwardHostInputs<'storage, Element> {
    shape: &'storage DenseProjectionShape,
    input: &'storage [Element],
    weight: &'storage [Element],
    bias: &'storage [Element],
}

impl<'storage, Element> DenseForwardHostInputs<'storage, Element> {
    /// Binds three borrowed buffers only after all semantic lengths match exactly.
    ///
    /// # Errors
    ///
    /// Returns [`DenseProjectionError`] for the first input, weight, or bias length mismatch.
    pub fn new(
        shape: &'storage DenseProjectionShape,
        input: &'storage [Element],
        weight: &'storage [Element],
        bias: &'storage [Element],
    ) -> Result<Self, DenseProjectionError> {
        require_count(shape, DenseTensorRole::Input, input.len())?;
        require_count(shape, DenseTensorRole::Weight, weight.len())?;
        require_count(shape, DenseTensorRole::Bias, bias.len())?;
        Ok(Self {
            shape,
            input,
            weight,
            bias,
        })
    }

    /// Returns the coupled semantic shape.
    #[must_use]
    pub const fn shape(&self) -> &DenseProjectionShape {
        self.shape
    }

    /// Returns the validated input buffer.
    #[must_use]
    pub const fn input(&self) -> &[Element] {
        self.input
    }

    /// Returns the validated `[output,input]` weight buffer.
    #[must_use]
    pub const fn weight(&self) -> &[Element] {
        self.weight
    }

    /// Returns the validated output-bias buffer.
    #[must_use]
    pub const fn bias(&self) -> &[Element] {
        self.bias
    }
}

fn shape(role: DenseTensorRole, dimensions: &[u64]) -> Result<TensorShape, DenseProjectionError> {
    TensorShape::new(dimensions)
        .map_err(|source| DenseProjectionError::InvalidShape { role, source })
}

fn require_count(
    shape: &DenseProjectionShape,
    role: DenseTensorRole,
    actual: usize,
) -> Result<(), DenseProjectionError> {
    let expected = shape.host_element_count(role)?;
    if actual != expected {
        return Err(DenseProjectionError::ElementCountMismatch {
            role,
            expected,
            actual,
        });
    }
    Ok(())
}

#[cfg(test)]
mod when_a_dense_projection_is_constructed {
    use super::*;

    #[test]
    fn should_retain_graph_shapes_when_dimensions_are_valid() {
        // Given: one bias-bearing dense projection with distinct dimensions.
        let shape = DenseProjectionShape::new(2, 3, 4);

        // When: the four semantic shapes are inspected.
        let observed = shape.as_ref().map(|shape| {
            (
                shape.input().dimensions(),
                shape.weight().dimensions(),
                shape.bias().dimensions(),
                shape.result().dimensions(),
            )
        });

        // Then: weight orientation and every coupled result dimension are exact.
        assert_eq!(
            observed,
            Ok((
                [2, 3].as_slice(),
                [4, 3].as_slice(),
                [4].as_slice(),
                [2, 4].as_slice(),
            ))
        );
    }

    #[test]
    fn should_name_role_when_a_derived_shape_overflows() {
        // Given: dimensions whose input extent exceeds unsigned 64-bit arithmetic.
        // When: the coupled dense shape is constructed.
        let observed = DenseProjectionShape::new(u64::MAX, 2, 1);

        // Then: the first invalid derived role is reported without allocation.
        assert_eq!(
            observed,
            Err(DenseProjectionError::InvalidShape {
                role: DenseTensorRole::Input,
                source: TensorShapeError::ElementCountOverflow,
            })
        );
    }

    #[test]
    fn should_name_role_when_a_dimension_is_zero() {
        // Given: a zero output width that invalidates the weight before allocation.
        // When: the coupled dense shape is constructed.
        let observed = DenseProjectionShape::new(2, 3, 0);

        // Then: the first affected role and exact dimension axis are preserved.
        assert_eq!(
            observed,
            Err(DenseProjectionError::InvalidShape {
                role: DenseTensorRole::Weight,
                source: TensorShapeError::ZeroDimension { axis: 0 },
            })
        );
    }
}

#[cfg(test)]
mod when_dense_host_inputs_are_bound {
    use super::*;

    #[test]
    fn should_borrow_all_buffers_when_lengths_match_the_shape() {
        // Given: exact storage for a two-by-three to four-wide projection.
        let shape = DenseProjectionShape::new(2, 3, 4);
        let input = [0.0_f32; 6];
        let weight = [0.0_f32; 12];
        let bias = [0.0_f32; 4];

        // When: the shared Rust-family host contract binds the buffers.
        let observed = shape
            .as_ref()
            .map_err(Clone::clone)
            .and_then(|shape| DenseForwardHostInputs::new(shape, &input, &weight, &bias));

        // Then: no buffer is copied and every exact length remains visible.
        assert_eq!(observed.as_ref().map(|values| values.input().len()), Ok(6));
        assert_eq!(
            observed.as_ref().map(|values| values.weight().len()),
            Ok(12)
        );
        assert_eq!(observed.as_ref().map(|values| values.bias().len()), Ok(4));
        assert_eq!(
            observed
                .as_ref()
                .map(|values| core::ptr::eq(values.input(), input.as_slice())),
            Ok(true)
        );
        assert_eq!(
            observed
                .as_ref()
                .map(|values| core::ptr::eq(values.weight(), weight.as_slice())),
            Ok(true)
        );
        assert_eq!(
            observed
                .as_ref()
                .map(|values| core::ptr::eq(values.bias(), bias.as_slice())),
            Ok(true)
        );
    }

    #[test]
    fn should_refuse_role_when_a_buffer_length_does_not_match() {
        // Given: a valid shape and a weight buffer missing one element.
        let shape = DenseProjectionShape::new(2, 3, 4);
        let input = [0.0_f32; 6];
        let weight = [0.0_f32; 11];
        let bias = [0.0_f32; 4];

        // When: the host contract binds the buffers.
        let observed = shape
            .as_ref()
            .map_err(Clone::clone)
            .and_then(|shape| DenseForwardHostInputs::new(shape, &input, &weight, &bias));

        // Then: the exact weight mismatch is returned before any backend sees storage.
        assert_eq!(
            observed,
            Err(DenseProjectionError::ElementCountMismatch {
                role: DenseTensorRole::Weight,
                expected: 12,
                actual: 11,
            })
        );
    }
}
