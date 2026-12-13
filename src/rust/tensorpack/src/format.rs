//! Shared frozen `TensorPack` v1 identity, widths, and limits.

/// Exact persisted-format contract identity.
pub const CONTRACT_ID: &str = "kamerton:tensorpack:1.0";
/// Exact 16-byte file magic: ASCII tag followed by four NUL bytes.
pub const MAGIC: [u8; 16] = *b"kamerton_tpk\0\0\0\0";
/// Supported major version.
pub const MAJOR_VERSION: u16 = 1;
/// Supported minor version.
pub const MINOR_VERSION: u16 = 0;
/// Fixed file-header extent.
pub const FILE_HEADER_BYTE_COUNT: usize = 32;
/// Required absolute payload alignment.
pub const PAYLOAD_ALIGNMENT_BYTE_COUNT: u32 = 64;
/// Required v1 file flags.
pub const FILE_FLAGS: u32 = 0;
/// Fixed tensor-record header extent before dimensions and name bytes.
pub const TENSOR_RECORD_HEADER_BYTE_COUNT: usize = 32;
/// Required v1 per-record flags.
pub const RECORD_FLAGS: u32 = 0;
/// Maximum strict UTF-8 tensor-name extent.
pub const MAXIMUM_NAME_BYTE_COUNT: usize = 512;
/// Maximum tensor rank.
pub const MAXIMUM_RANK: usize = 8;
/// Exact persisted-format media type.
pub const MEDIA_TYPE: &str = "application/vnd.kamerton.tensorpack.v1";

#[cfg(test)]
mod when_tensorpack_format_identity_is_inspected {
    use super::{
        CONTRACT_ID, FILE_FLAGS, FILE_HEADER_BYTE_COUNT, MAGIC, MAJOR_VERSION,
        MAXIMUM_NAME_BYTE_COUNT, MAXIMUM_RANK, MEDIA_TYPE, MINOR_VERSION,
        PAYLOAD_ALIGNMENT_BYTE_COUNT, RECORD_FLAGS, TENSOR_RECORD_HEADER_BYTE_COUNT,
    };

    #[test]
    fn should_match_frozen_values_when_version_one_format_is_inspected() {
        // Given: the independently restated TENSORPACK-001 v1 constants.

        // When: the Rust format values are inspected.
        let observed = (
            MAGIC,
            MAJOR_VERSION,
            MINOR_VERSION,
            FILE_HEADER_BYTE_COUNT,
            PAYLOAD_ALIGNMENT_BYTE_COUNT,
            FILE_FLAGS,
            TENSOR_RECORD_HEADER_BYTE_COUNT,
            RECORD_FLAGS,
            MAXIMUM_NAME_BYTE_COUNT,
            MAXIMUM_RANK,
            CONTRACT_ID,
            MEDIA_TYPE,
        );

        // Then: every identity, width, flag, and limit is exact.
        assert_eq!(
            observed,
            (
                *b"kamerton_tpk\0\0\0\0",
                1,
                0,
                32,
                64,
                0,
                32,
                0,
                512,
                8,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
            )
        );
    }
}
