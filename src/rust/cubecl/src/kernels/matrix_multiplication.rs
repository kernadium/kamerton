//! Manual arithmetic-unattested CubeCL matrix-multiplication probe.

#[path = "matrix_multiplication/kernel.rs"]
mod kernel;

#[cfg(test)]
#[path = "matrix_multiplication/when_matrix_multiplication_is_exercised_tests.rs"]
mod when_matrix_multiplication_is_exercised_tests;

use kamerton_contracts::v1::TensorShape;

use crate::graph_support::{empty_tensor, read_checked, upload_tensor};
use crate::host_boundary::{
    HostTensorShape, RankTwoHostShape, require_count, validate_host_values,
};
use crate::{CubeClGraphError, CubeClGraphStage, CubeClGraphTensorRole};

/// Exact borrowed fp32 host operands for one rank-two matrix-multiplication probe.
///
/// The DTO is an ephemeral contiguous host-ingress boundary, not a resident tensor-view or graph
/// seam. It owns only the checked fresh result shape; both input shapes and value buffers remain
/// borrowed.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixMultiplicationHostRequest<'storage> {
    left_shape: RankTwoHostShape<'storage>,
    right_shape: RankTwoHostShape<'storage>,
    result_shape: TensorShape,
    result_dimensions: [usize; 2],
    result_element_count: usize,
    left: &'storage [f32],
    right: &'storage [f32],
}

impl<'storage> MatrixMultiplicationHostRequest<'storage> {
    /// Validates ranks, contracted dimensions, result extent, exact buffers, and finite values.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives storage when a boundary is invalid.
    pub fn new(
        left_shape: &'storage TensorShape,
        left: &'storage [f32],
        right_shape: &'storage TensorShape,
        right: &'storage [f32],
    ) -> Result<Self, CubeClGraphError> {
        let left_shape = RankTwoHostShape::new(left_shape, CubeClGraphTensorRole::MatrixLeft)?;
        let right_shape = RankTwoHostShape::new(right_shape, CubeClGraphTensorRole::MatrixRight)?;
        let left_dimensions = left_shape.shared().dimensions();
        let right_dimensions = right_shape.shared().dimensions();
        let (output_rows, shared_dimension) = (left_dimensions[0], left_dimensions[1]);
        let (right_shared_dimension, output_columns) = (right_dimensions[0], right_dimensions[1]);
        if shared_dimension != right_shared_dimension {
            return Err(CubeClGraphError::SharedDimensionMismatch {
                left: shared_dimension,
                right: right_shared_dimension,
            });
        }
        let result_shape = checked_result_shape(output_rows, output_columns)?;
        let result_host = HostTensorShape::new(&result_shape, CubeClGraphTensorRole::MatrixResult)?;
        let result_dimensions = [result_host.dimensions()[0], result_host.dimensions()[1]];
        let result_element_count = result_host.element_count();
        require_count(
            CubeClGraphTensorRole::MatrixLeft,
            left_shape.element_count(),
            left.len(),
        )?;
        require_count(
            CubeClGraphTensorRole::MatrixRight,
            right_shape.element_count(),
            right.len(),
        )?;
        validate_host_values(CubeClGraphTensorRole::MatrixLeft, left)?;
        validate_host_values(CubeClGraphTensorRole::MatrixRight, right)?;
        Ok(Self {
            left_shape,
            right_shape,
            result_shape,
            result_dimensions,
            result_element_count,
            left,
            right,
        })
    }

    /// Returns the borrowed left shape `[output_rows, shared_dimension]`.
    #[must_use]
    pub const fn left_shape(&self) -> &TensorShape {
        self.left_shape.shared()
    }

    /// Returns the borrowed right shape `[shared_dimension, output_columns]`.
    #[must_use]
    pub const fn right_shape(&self) -> &TensorShape {
        self.right_shape.shared()
    }

    /// Returns the checked fresh result shape `[output_rows, output_columns]`.
    #[must_use]
    pub const fn result_shape(&self) -> &TensorShape {
        &self.result_shape
    }

    /// Returns the validated borrowed left operand.
    #[must_use]
    pub const fn left(&self) -> &[f32] {
        self.left
    }

    /// Returns the validated borrowed right operand.
    #[must_use]
    pub const fn right(&self) -> &[f32] {
        self.right
    }
}

/// Fresh canonical row-major host result from one matrix-multiplication probe.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixMultiplicationResult {
    shape: TensorShape,
    values: Vec<f32>,
}

impl MatrixMultiplicationResult {
    /// Returns the fresh result shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the fresh canonical row-major values.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// Executes `[M,K] x [K,N] -> [M,N]` through one manual fp32 CubeCL launch.
///
/// One work unit owns each output and visits the complete shared dimension in ascending order. The
/// fresh output is synchronized and finite-checked before publication. There is no bias or cache
/// participation. This contiguous host-probe route is untuned, arithmetic-unattested, nonresident,
/// unregistered, and not conformance-eligible; it makes no claim about emitted backend arithmetic.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] for invalid allocation or launch extents, synchronization failure,
/// malformed readback, or a nonfinite stored result.
pub fn execute_matrix_multiplication_unattested(
    device: &cubecl::Device,
    request: MatrixMultiplicationHostRequest<'_>,
) -> Result<MatrixMultiplicationResult, CubeClGraphError> {
    let client = device.client();
    let left_dimensions = request.left_shape.matrix_dimensions();
    let right_dimensions = request.right_shape.matrix_dimensions();
    let left = upload_tensor(&client, &left_dimensions, request.left)?;
    let right = upload_tensor(&client, &right_dimensions, request.right)?;
    let stage = CubeClGraphStage::MatrixMultiplicationResult;
    let result = empty_tensor(&client, stage, &request.result_dimensions)?;
    kernel::launch(
        &client,
        request.result_element_count,
        left_dimensions[1],
        right_dimensions[1],
        &left,
        &right,
        &result,
    )?;
    Ok(MatrixMultiplicationResult {
        shape: request.result_shape,
        values: read_checked(&client, result, stage, request.result_element_count)?,
    })
}

fn checked_result_shape(
    output_rows: u64,
    output_columns: u64,
) -> Result<TensorShape, CubeClGraphError> {
    TensorShape::new(&[output_rows, output_columns]).map_err(|_error| {
        CubeClGraphError::MatrixResultShapeOutOfRange {
            output_rows,
            output_columns,
        }
    })
}
