//! Shared rust_burn parameter registration and canonical binary32 checkpoint payload conversion.

use burn::tensor::{DType, TensorData};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BurnParameterReadbackError {
    AllocationFailed,
    ShapeOrDataTypeMismatch,
    NonFiniteValue { index: usize },
}

pub(crate) fn binary32_payload(
    dimensions: &[u64],
    data: &TensorData,
) -> Result<Vec<u8>, BurnParameterReadbackError> {
    if data.dtype() != DType::F32 || !shape_matches(dimensions, data.shape().as_slice()) {
        return Err(BurnParameterReadbackError::ShapeOrDataTypeMismatch);
    }
    let values = data
        .as_slice::<f32>()
        .map_err(|_error| BurnParameterReadbackError::ShapeOrDataTypeMismatch)?;
    if let Some((index, _value)) = values
        .iter()
        .enumerate()
        .find(|(_index, value)| !value.is_finite())
    {
        return Err(BurnParameterReadbackError::NonFiniteValue { index });
    }
    kamerton_tensorpack::encode_binary32_payload(values).map_err(|error| match error {
        kamerton_tensorpack::Binary32PayloadEncodeError::ByteCountOverflow
        | kamerton_tensorpack::Binary32PayloadEncodeError::AllocationFailed => {
            BurnParameterReadbackError::AllocationFailed
        }
    })
}

fn shape_matches(expected: &[u64], actual: &[usize]) -> bool {
    actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(actual, expected)| {
            u64::try_from(*actual).is_ok_and(|actual| actual == *expected)
        })
}
