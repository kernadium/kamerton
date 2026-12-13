//! CubeCL explicit checkpoint and diagnostic readback adapter for resident optimizer allocations.

use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::ElementDataType;

use super::{CubeClOptimizerAllocation, CubeClOptimizerAllocationPort};
use crate::optimizer::{
    OptimizerStateAllocationError, OptimizerStateDumpPort, OptimizerStateTensorDescriptor,
};

impl OptimizerStateDumpPort for CubeClOptimizerAllocationPort<'_> {
    type Allocation = CubeClOptimizerAllocation;

    fn synchronize_checkpoint(&self) -> Result<(), OptimizerStateAllocationError> {
        self.client
            .flush()
            .map_err(|error| OptimizerStateAllocationError::Runtime {
                operation: "optimizer checkpoint synchronization",
                detail: error.to_string(),
            })
    }

    fn readback(
        &self,
        descriptor: &OptimizerStateTensorDescriptor,
        allocation: &Self::Allocation,
    ) -> Result<Vec<u8>, OptimizerStateAllocationError> {
        authenticate_tensor(descriptor, allocation.tensor())?;
        #[cfg(test)]
        crate::transfer_observation::optimizer();
        let bytes = self
            .client
            .read_one(allocation.tensor().handle.clone())
            .map_err(|error| OptimizerStateAllocationError::Runtime {
                operation: "optimizer checkpoint readback",
                detail: error.to_string(),
            })?;
        canonical_payload(descriptor, &bytes)
    }
}

fn authenticate_tensor(
    descriptor: &OptimizerStateTensorDescriptor,
    tensor: &TensorHandle,
) -> Result<(), OptimizerStateAllocationError> {
    let expected_type = super::state_element_type(descriptor.data_type())
        .ok_or_else(|| checkpoint_error("unsupported optimizer state checkpoint dtype"))?;
    let valid_shape = tensor.shape().len() == descriptor.shape().rank()
        && tensor
            .shape()
            .iter()
            .zip(descriptor.shape().dimensions())
            .all(|(actual, expected)| u64::try_from(*actual) == Ok(*expected));
    if tensor.dtype == expected_type && valid_shape {
        Ok(())
    } else {
        Err(checkpoint_error(
            "resident tensor metadata does not match its state descriptor",
        ))
    }
}

fn canonical_payload(
    descriptor: &OptimizerStateTensorDescriptor,
    runtime_bytes: &[u8],
) -> Result<Vec<u8>, OptimizerStateAllocationError> {
    require_exact_extent(descriptor, runtime_bytes)?;
    match descriptor.data_type() {
        ElementDataType::Binary32 => canonical_binary32(runtime_bytes),
        ElementDataType::Unsigned64 => canonical_unsigned64(runtime_bytes),
        ElementDataType::Unsigned8 => copy_bytes(runtime_bytes),
        _ => Err(checkpoint_error(
            "unsupported optimizer state checkpoint dtype",
        )),
    }
}

fn require_exact_extent(
    descriptor: &OptimizerStateTensorDescriptor,
    runtime_bytes: &[u8],
) -> Result<(), OptimizerStateAllocationError> {
    let element_size = usize::try_from(descriptor.data_type().byte_count())
        .map_err(|_| OptimizerStateAllocationError::ExtentUnrepresentable)?;
    let expected = usize::try_from(descriptor.shape().element_count())
        .map_err(|_| OptimizerStateAllocationError::ExtentUnrepresentable)?
        .checked_mul(element_size)
        .ok_or(OptimizerStateAllocationError::ExtentUnrepresentable)?;
    if runtime_bytes.len() == expected {
        Ok(())
    } else {
        Err(OptimizerStateAllocationError::Runtime {
            operation: "optimizer checkpoint readback",
            detail: "resident payload byte count does not match its state descriptor".to_owned(),
        })
    }
}

fn canonical_binary32(bytes: &[u8]) -> Result<Vec<u8>, OptimizerStateAllocationError> {
    let (words, remainder) = bytes.as_chunks::<4>();
    require_complete_words(remainder)?;
    let mut canonical = fallible_bytes(bytes.len())?;
    for word in words {
        canonical.extend_from_slice(&u32::from_ne_bytes(*word).to_le_bytes());
    }
    Ok(canonical)
}

fn canonical_unsigned64(bytes: &[u8]) -> Result<Vec<u8>, OptimizerStateAllocationError> {
    let (words, remainder) = bytes.as_chunks::<8>();
    require_complete_words(remainder)?;
    let mut canonical = fallible_bytes(bytes.len())?;
    for word in words {
        canonical.extend_from_slice(&u64::from_ne_bytes(*word).to_le_bytes());
    }
    Ok(canonical)
}

fn require_complete_words(remainder: &[u8]) -> Result<(), OptimizerStateAllocationError> {
    if remainder.is_empty() {
        Ok(())
    } else {
        Err(OptimizerStateAllocationError::ExtentUnrepresentable)
    }
}

fn copy_bytes(bytes: &[u8]) -> Result<Vec<u8>, OptimizerStateAllocationError> {
    let mut copied = fallible_bytes(bytes.len())?;
    copied.extend_from_slice(bytes);
    Ok(copied)
}

fn fallible_bytes(capacity: usize) -> Result<Vec<u8>, OptimizerStateAllocationError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|_| OptimizerStateAllocationError::AllocationFailed)?;
    Ok(bytes)
}

fn checkpoint_error(detail: &'static str) -> OptimizerStateAllocationError {
    OptimizerStateAllocationError::Runtime {
        operation: "optimizer checkpoint descriptor authentication",
        detail: detail.to_owned(),
    }
}
