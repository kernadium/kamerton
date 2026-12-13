//! Shared caller-selected bounded-reader resource limits and descriptor budget calculation.

use kamerton_contracts::v1::ElementDataType;

use crate::{
    FILE_HEADER_BYTE_COUNT, PAYLOAD_ALIGNMENT_BYTE_COUNT, TENSOR_RECORD_HEADER_BYTE_COUNT,
    TensorRecord,
};

/// Caller-selected file, tensor-count, and retained-payload limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorPackResourceBudget {
    file_bytes: u64,
    tensors: u32,
    payload_bytes: u64,
}

impl TensorPackResourceBudget {
    /// Creates one fixed-width resource budget.
    #[must_use]
    pub const fn new(
        maximum_file_byte_count: u64,
        maximum_tensor_count: u32,
        maximum_total_payload_byte_count: u64,
    ) -> Self {
        Self {
            file_bytes: maximum_file_byte_count,
            tensors: maximum_tensor_count,
            payload_bytes: maximum_total_payload_byte_count,
        }
    }

    /// Returns the configured maximum file extent.
    #[must_use]
    pub const fn maximum_file_byte_count(self) -> u64 {
        self.file_bytes
    }

    /// Returns the maximum declared tensor count.
    #[must_use]
    pub const fn maximum_tensor_count(self) -> u32 {
        self.tensors
    }

    /// Returns the maximum sum of retained payload extents.
    #[must_use]
    pub const fn maximum_total_payload_byte_count(self) -> u64 {
        self.payload_bytes
    }
}

/// Computes the exact TensorPack v1 file, tensor-count, and payload byte budget for an ordered
/// sequence of `(canonical_name, data_type, dimensions)` record descriptors.
///
/// Returns `None` if any extent or alignment calculation overflows.
#[must_use]
pub fn exact_tensorpack_resource_budget<'a>(
    descriptors: impl ExactSizeIterator<Item = (&'a str, ElementDataType, &'a [u64])>,
) -> Option<TensorPackResourceBudget> {
    let tensor_count = u32::try_from(descriptors.len()).ok()?;
    let mut file_bytes = u64::try_from(FILE_HEADER_BYTE_COUNT).ok()?;
    let mut payload_bytes = 0_u64;
    for (name, data_type, dimensions) in descriptors {
        let mut elements = 1_u64;
        for dimension in dimensions {
            elements = elements.checked_mul(*dimension)?;
        }
        let payload = elements.checked_mul(data_type.byte_count())?;
        payload_bytes = payload_bytes.checked_add(payload)?;
        file_bytes = advance_record_offset(file_bytes, name, dimensions.len(), payload)?;
    }
    Some(TensorPackResourceBudget::new(
        file_bytes,
        tensor_count,
        payload_bytes,
    ))
}

/// Verifies that decoded TensorPack records match an expected ordered descriptor inventory
/// in name, element data type, and exact dimensions.
#[must_use]
pub fn verify_record_inventory<'a>(
    expected: impl ExactSizeIterator<Item = (&'a str, ElementDataType, &'a [u64])>,
    observed: &[TensorRecord],
) -> bool {
    if expected.len() != observed.len() {
        return false;
    }
    expected
        .zip(observed)
        .all(|((name, data_type, dimensions), record)| {
            name == record.name().as_str()
                && data_type == record.data_type()
                && dimensions == record.dimensions()
        })
}

fn advance_record_offset(offset: u64, name: &str, rank: usize, payload_bytes: u64) -> Option<u64> {
    let header = u64::try_from(TENSOR_RECORD_HEADER_BYTE_COUNT).ok()?;
    let rank = u64::try_from(rank).ok()?;
    let dimension_bytes = rank.checked_mul(u64::try_from(size_of::<u64>()).ok()?)?;
    let name_bytes = u64::try_from(name.len()).ok()?;
    let before_payload = offset
        .checked_add(header)?
        .checked_add(dimension_bytes)?
        .checked_add(name_bytes)?;
    let alignment = u64::from(PAYLOAD_ALIGNMENT_BYTE_COUNT);
    let padding = (alignment - before_payload % alignment) % alignment;
    before_payload
        .checked_add(padding)?
        .checked_add(payload_bytes)
}
