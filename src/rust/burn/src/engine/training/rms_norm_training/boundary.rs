//! Burn tensor upload, dtype, and synchronized boundary-read helpers.

#[cfg(test)]
use burn::tensor::{DType, Device, FloatDType, Tensor};
use burn::tensor::{TensorData, bf16};

use crate::engine::boolean_status::read_boolean_values;
use crate::{BurnGraphError, BurnGraphStage, BurnGraphTensorRole};

#[cfg(test)]
pub(super) const BOUNDARY_TENSOR_COUNT: usize = 5;

#[cfg(test)]
pub(in crate::engine) fn upload_bfloat16_matrix(
    values: &[f32],
    shape: [usize; 2],
    device: &Device,
) -> Tensor<2> {
    let tensor: Tensor<2> = Tensor::from_data(
        TensorData::new(values.to_vec(), shape),
        (device, DType::F32),
    );
    tensor.cast(FloatDType::BF16)
}

#[cfg(test)]
pub(in crate::engine) fn require_dtype<const RANK: usize>(
    tensor: &Tensor<RANK>,
    expected: DType,
    stage: BurnGraphStage,
) -> Result<(), BurnGraphError> {
    let actual = tensor.dtype();
    if actual == expected {
        Ok(())
    } else {
        Err(BurnGraphError::TensorRead {
            stage,
            detail: format!("observed dtype {actual:?}; expected {expected:?}"),
        })
    }
}

pub(in crate::engine) fn read_bfloat16_values(
    data: &TensorData,
    stage: BurnGraphStage,
    expected: usize,
    gradient_role: Option<BurnGraphTensorRole>,
) -> Result<Vec<bf16>, BurnGraphError> {
    read_finite_values(data, stage, expected, gradient_role, bf16::is_finite)
}

pub(in crate::engine) fn read_binary32_values(
    data: &TensorData,
    stage: BurnGraphStage,
    expected: usize,
    gradient_role: Option<BurnGraphTensorRole>,
) -> Result<Vec<f32>, BurnGraphError> {
    read_finite_values(data, stage, expected, gradient_role, f32::is_finite)
}

/// Refuses the first row whose statistic the device found not to be finite.
pub(in crate::engine) fn require_finite_rows(
    finite_rows: &TensorData,
    stage: BurnGraphStage,
    expected: usize,
) -> Result<(), BurnGraphError> {
    let finite_rows =
        read_boolean_values(finite_rows).ok_or_else(|| BurnGraphError::TensorRead {
            stage,
            detail: format!("{:?} data holds no truth values", finite_rows.dtype()),
        })?;
    validate_materialized_count(stage, expected, finite_rows.len())?;
    match finite_rows.iter().position(|finite| !finite) {
        Some(row) => Err(nonfinite_error(stage, None, row)),
        None => Ok(()),
    }
}

/// Copies one synchronized boundary tensor of `Element` values, refusing a wrong element count
/// and naming the first nonfinite value.
fn read_finite_values<Element: burn::tensor::Element>(
    data: &TensorData,
    stage: BurnGraphStage,
    expected: usize,
    gradient_role: Option<BurnGraphTensorRole>,
    is_finite: fn(Element) -> bool,
) -> Result<Vec<Element>, BurnGraphError> {
    let values = data
        .as_slice::<Element>()
        .map(<[Element]>::to_vec)
        .map_err(|error| BurnGraphError::TensorRead {
            stage,
            detail: format!("{error:?}"),
        })?;
    validate_materialized_count(stage, expected, values.len())?;
    if let Some(index) = values.iter().position(|value| !is_finite(*value)) {
        return Err(nonfinite_error(stage, gradient_role, index));
    }
    Ok(values)
}

fn validate_materialized_count(
    stage: BurnGraphStage,
    expected: usize,
    actual: usize,
) -> Result<(), BurnGraphError> {
    if actual == expected {
        Ok(())
    } else {
        Err(BurnGraphError::TensorElementCountMismatch {
            stage,
            expected,
            actual,
        })
    }
}

const fn nonfinite_error(
    stage: BurnGraphStage,
    gradient_role: Option<BurnGraphTensorRole>,
    index: usize,
) -> BurnGraphError {
    match gradient_role {
        Some(role) => BurnGraphError::NonFiniteGradient { role, index },
        None => BurnGraphError::NonFiniteMaterialized { stage, index },
    }
}
