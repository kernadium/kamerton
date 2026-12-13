//! Existing canonical payload and representation checks at one explicit export boundary.

use burn::tensor::TensorData;
use kamerton_contracts::v1::ElementDataType;

use super::{BurnOptimizerComparisonExportError, ExportTensorDescriptor};

#[cfg(test)]
pub(super) fn binary32_values_payload(
    descriptor: &ExportTensorDescriptor,
    values: &[f32],
) -> Result<Vec<u8>, BurnOptimizerComparisonExportError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(BurnOptimizerComparisonExportError::NonFiniteDeviceTensor {
            canonical_name: descriptor.name.as_str().into(),
        });
    }
    let byte_count = values
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or(BurnOptimizerComparisonExportError::AllocationFailed)?;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(byte_count)
        .map_err(|_error| BurnOptimizerComparisonExportError::AllocationFailed)?;
    for value in values {
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(payload)
}

pub(super) fn unsigned8_payload(
    descriptor: &ExportTensorDescriptor,
    data: &TensorData,
) -> Result<Vec<u8>, BurnOptimizerComparisonExportError> {
    let values = data
        .as_slice::<u8>()
        .map_err(|_error| invalid_device_tensor(descriptor))?;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(values.len())
        .map_err(|_error| BurnOptimizerComparisonExportError::AllocationFailed)?;
    payload.extend_from_slice(values);
    Ok(payload)
}

pub(super) fn unsigned64_payload(
    descriptor: &ExportTensorDescriptor,
    data: &TensorData,
) -> Result<Vec<u8>, BurnOptimizerComparisonExportError> {
    let values = data
        .as_slice::<u64>()
        .map_err(|_error| invalid_device_tensor(descriptor))?;
    let [value] = values else {
        return Err(invalid_device_tensor(descriptor));
    };
    Ok(value.to_le_bytes().to_vec())
}

pub(super) fn shape_matches(descriptor: &ExportTensorDescriptor, data: &TensorData) -> bool {
    let actual = data.shape().as_slice();
    if descriptor.dimensions.is_empty() {
        return descriptor.data_type == ElementDataType::Unsigned64 && actual == [1];
    }
    actual.len() == descriptor.dimensions.len()
        && actual.iter().zip(&descriptor.dimensions).all(
            |(actual_dimension, expected_dimension)| {
                u64::try_from(*actual_dimension) == Ok(*expected_dimension)
            },
        )
}

pub(super) fn invalid_device_tensor(
    descriptor: &ExportTensorDescriptor,
) -> BurnOptimizerComparisonExportError {
    BurnOptimizerComparisonExportError::InvalidDeviceTensor {
        canonical_name: descriptor.name.as_str().to_owned(),
    }
}
