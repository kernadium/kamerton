//! Backend-free `TensorPack` v1 format and value primitives.

mod crc32;
mod element_data_type;
mod error;
mod format;
mod name;
mod reader;
mod record;
mod resource_budget;
mod snapshot_inventory;
mod writer;
pub use snapshot_inventory::{SnapshotInventoryError, snapshot_record_inventory};

pub use crc32::crc32_iso_hdlc;
pub use error::{Binary32PayloadDecodeError, Binary32PayloadEncodeError, TensorPackError};
pub use format::{
    CONTRACT_ID, FILE_FLAGS, FILE_HEADER_BYTE_COUNT, MAGIC, MAJOR_VERSION, MAXIMUM_NAME_BYTE_COUNT,
    MAXIMUM_RANK, MEDIA_TYPE, MINOR_VERSION, PAYLOAD_ALIGNMENT_BYTE_COUNT, RECORD_FLAGS,
    TENSOR_RECORD_HEADER_BYTE_COUNT,
};
pub use name::TensorName;
pub use reader::{
    decode_binary32_payload, decode_tensorpack, read_tensorpack_record, tensorpack_sha256,
};
pub use record::TensorRecord;
pub use resource_budget::{
    TensorPackResourceBudget, exact_tensorpack_resource_budget, verify_record_inventory,
};
pub use writer::{encode_binary32_payload, encode_tensorpack};

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;

#[cfg(test)]
mod when_tensorpack_errors_are_reported_tests;
#[cfg(test)]
mod when_tensorpack_is_read_tests;
