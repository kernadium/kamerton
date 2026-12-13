//! Exact record inventory projection shared by Rust snapshot producers and consumers.
use crate::element_data_type::element_data_type_code;
use crate::{
    FILE_HEADER_BYTE_COUNT, PAYLOAD_ALIGNMENT_BYTE_COUNT, TENSOR_RECORD_HEADER_BYTE_COUNT,
    TensorPackError, TensorPackResourceBudget, decode_tensorpack,
};
use kamerton_contracts::v1::{
    ElementDataType, ProtocolJsonValue,
    snapshot_json::{array, object, string},
};
use kamerton_cryptography::sha256_hex;

/// A malformed container or a refused snapshot record representation.
#[derive(Debug)]
pub enum SnapshotInventoryError {
    /// The authenticated bytes do not decode as a TensorPack.
    TensorPack(TensorPackError),
    /// A record's element type is outside the caller's admitted snapshot types.
    DataType,
    /// An offset computation overflowed the host extent.
    ExtentOverflow,
    /// The projected end differs from the complete container length.
    ExtentMismatch,
}

impl core::fmt::Display for SnapshotInventoryError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TensorPack(error) => error.fmt(formatter),
            Self::DataType => formatter.write_str("snapshot payload dtype is not admitted"),
            Self::ExtentOverflow => formatter.write_str("snapshot extent overflow"),
            Self::ExtentMismatch => formatter.write_str("snapshot inventory extent differs"),
        }
    }
}
impl std::error::Error for SnapshotInventoryError {}

/// Projects exact wire offsets and shapes from an authenticated TensorPack.
///
/// The caller supplies the snapshot's admitted element types; no tensor values are evaluated.
///
/// # Errors
/// Refuses invalid containers, unadmitted element types or inconsistent extents.
pub fn snapshot_record_inventory(
    bytes: &[u8],
    allowed_dtypes: &[ElementDataType],
) -> Result<ProtocolJsonValue, SnapshotInventoryError> {
    let count = u32::try_from(bytes.len() / TENSOR_RECORD_HEADER_BYTE_COUNT).unwrap_or(u32::MAX);
    let records = decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(bytes.len() as u64, count, bytes.len() as u64),
    )
    .map_err(SnapshotInventoryError::TensorPack)?;
    let mut offset = FILE_HEADER_BYTE_COUNT;
    let mut rows = Vec::new();
    for record in records {
        if !allowed_dtypes.contains(&record.data_type()) {
            return Err(SnapshotInventoryError::DataType);
        }
        let header = TENSOR_RECORD_HEADER_BYTE_COUNT
            + size_of_val(record.dimensions())
            + record.name().as_bytes().len();
        offset = offset
            .checked_add(header)
            .ok_or(SnapshotInventoryError::ExtentOverflow)?;
        let alignment = PAYLOAD_ALIGNMENT_BYTE_COUNT as usize;
        offset = offset
            .checked_add((alignment - offset % alignment) % alignment)
            .ok_or(SnapshotInventoryError::ExtentOverflow)?;
        rows.push(object(vec![
            ("name", string(record.name().as_str())),
            (
                "dtype_code",
                ProtocolJsonValue::Number(
                    element_data_type_code(record.data_type())
                        .to_string()
                        .into(),
                ),
            ),
            (
                "shape_dimensions",
                array(record.dimensions().iter().map(string)),
            ),
            ("payload_offset_bytes", string(offset)),
            ("payload_byte_count", string(record.payload().len())),
        ]));
        offset = offset
            .checked_add(record.payload().len())
            .ok_or(SnapshotInventoryError::ExtentOverflow)?;
    }
    if offset != bytes.len() {
        return Err(SnapshotInventoryError::ExtentMismatch);
    }
    Ok(array(rows))
}
