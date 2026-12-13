//! Inner-backend allocation for rust_burn-owned resident optimizer state.

use burn::tensor::{DType, Int, Tensor, TensorData};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::{BurnOptimizerTensor, OptimizerStateAllocationError, OptimizerStateInitialValue};

pub(super) fn allocate_tensor(
    device: &burn::tensor::Device,
    shape: &TensorShape,
    data_type: ElementDataType,
    initial_value: OptimizerStateInitialValue,
) -> Result<BurnOptimizerTensor, OptimizerStateAllocationError> {
    match (shape.dimensions(), data_type, initial_value) {
        ([length], ElementDataType::Binary32, initial_value) => {
            let fill = binary32_fill(initial_value)?;
            Ok(BurnOptimizerTensor::Binary32RankOne(Tensor::full(
                [dimension(*length)?],
                fill,
                (device, DType::F32),
            )))
        }
        ([rows, columns], ElementDataType::Binary32, initial_value) => {
            let fill = binary32_fill(initial_value)?;
            Ok(BurnOptimizerTensor::Binary32RankTwo(Tensor::full(
                [dimension(*rows)?, dimension(*columns)?],
                fill,
                (device, DType::F32),
            )))
        }
        ([rows, columns], ElementDataType::Unsigned8, initial_value) => {
            let fill = unsigned8_fill(initial_value)?;
            Ok(BurnOptimizerTensor::Unsigned8RankTwo(Tensor::full(
                [dimension(*rows)?, dimension(*columns)?],
                fill,
                (device, DType::U8),
            )))
        }
        ([], ElementDataType::Unsigned64, OptimizerStateInitialValue::ZeroUnsigned64) => {
            // Burn's public tensor API rejects rank zero. This private one-element carrier retains
            // the exact semantic rank-zero descriptor owned by OptimizerStateTensor.
            Ok(BurnOptimizerTensor::Unsigned64Scalar(
                Tensor::<1, Int>::zeros([1], (device, DType::U64)),
            ))
        }
        _ => Err(OptimizerStateAllocationError::UnsupportedDescriptor),
    }
}

pub(super) fn upload_tensor(
    device: &burn::tensor::Device,
    shape: &TensorShape,
    data_type: ElementDataType,
    payload: &[u8],
) -> Result<BurnOptimizerTensor, OptimizerStateAllocationError> {
    match (shape.dimensions(), data_type) {
        ([length], ElementDataType::Binary32) => {
            let length = dimension(*length)?;
            let values = binary32_values(payload, length)?;
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            Ok(BurnOptimizerTensor::Binary32RankOne(Tensor::from_data(
                TensorData::new(values, [length]),
                (device, DType::F32),
            )))
        }
        ([rows, columns], ElementDataType::Binary32) => {
            let dimensions = [dimension(*rows)?, dimension(*columns)?];
            let values = binary32_values(payload, element_count(dimensions)?)?;
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            Ok(BurnOptimizerTensor::Binary32RankTwo(Tensor::from_data(
                TensorData::new(values, dimensions),
                (device, DType::F32),
            )))
        }
        ([rows, columns], ElementDataType::Unsigned8) => {
            let dimensions = [dimension(*rows)?, dimension(*columns)?];
            let values = unsigned8_values(payload, element_count(dimensions)?)?;
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            Ok(BurnOptimizerTensor::Unsigned8RankTwo(Tensor::from_data(
                TensorData::new(values, dimensions),
                (device, DType::U8),
            )))
        }
        ([], ElementDataType::Unsigned64) => {
            let bytes: [u8; size_of::<u64>()] = payload
                .try_into()
                .map_err(|_error| OptimizerStateAllocationError::UnsupportedDescriptor)?;
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            Ok(BurnOptimizerTensor::Unsigned64Scalar(Tensor::from_data(
                TensorData::new(vec![u64::from_le_bytes(bytes)], [1]),
                (device, DType::U64),
            )))
        }
        _ => Err(OptimizerStateAllocationError::UnsupportedDescriptor),
    }
}

fn binary32_values(
    payload: &[u8],
    element_count: usize,
) -> Result<Vec<f32>, OptimizerStateAllocationError> {
    let expected = element_count
        .checked_mul(size_of::<f32>())
        .ok_or(OptimizerStateAllocationError::UnsupportedDescriptor)?;
    if payload.len() != expected {
        return Err(OptimizerStateAllocationError::UnsupportedDescriptor);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(element_count)
        .map_err(|_error| OptimizerStateAllocationError::AllocationFailed)?;
    for word in payload.as_chunks::<4>().0 {
        values.push(f32::from_bits(u32::from_le_bytes(*word)));
    }
    Ok(values)
}

fn unsigned8_values(
    payload: &[u8],
    element_count: usize,
) -> Result<Vec<u8>, OptimizerStateAllocationError> {
    if payload.len() != element_count {
        return Err(OptimizerStateAllocationError::UnsupportedDescriptor);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(element_count)
        .map_err(|_error| OptimizerStateAllocationError::AllocationFailed)?;
    values.extend_from_slice(payload);
    Ok(values)
}

fn element_count(dimensions: [usize; 2]) -> Result<usize, OptimizerStateAllocationError> {
    dimensions[0]
        .checked_mul(dimensions[1])
        .ok_or(OptimizerStateAllocationError::UnsupportedDescriptor)
}

fn binary32_fill(value: OptimizerStateInitialValue) -> Result<f32, OptimizerStateAllocationError> {
    match value {
        OptimizerStateInitialValue::PositiveZeroBinary32 => Ok(0.0),
        OptimizerStateInitialValue::PositiveOneBinary32 => Ok(1.0),
        _ => Err(OptimizerStateAllocationError::UnsupportedDescriptor),
    }
}

fn unsigned8_fill(value: OptimizerStateInitialValue) -> Result<u8, OptimizerStateAllocationError> {
    match value {
        OptimizerStateInitialValue::FirstMomentPositiveZeroCode => {
            Ok(BlockwiseQ8MomentKind::First.zero_code())
        }
        OptimizerStateInitialValue::SecondMomentZeroCode => {
            Ok(BlockwiseQ8MomentKind::Second.zero_code())
        }
        _ => Err(OptimizerStateAllocationError::UnsupportedDescriptor),
    }
}

fn dimension(value: u64) -> Result<usize, OptimizerStateAllocationError> {
    usize::try_from(value).map_err(|_error| OptimizerStateAllocationError::UnsupportedDescriptor)
}

pub(super) fn copy_allocation_text(value: &str) -> Result<String, OptimizerStateAllocationError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| OptimizerStateAllocationError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
