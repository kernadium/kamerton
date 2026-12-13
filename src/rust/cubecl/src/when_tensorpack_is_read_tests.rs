//! Consumer proof for the shared Rust-family TensorPack read operation.

use super::{TensorPackResourceBudget, read_tensor_pack};

const KNOWN_EMPTY_WIRE: &[u8; 32] = b"kamerton_tpk\0\0\0\0\x01\0\0\0\0\0\0\0\x40\0\0\0\0\0\0\0";
const KNOWN_EMPTY_SHA256: &str = "716db4bc4e22d394eaffedb56e8bb9ec2140f8248a0284a89f9e24268410e863";

#[test]
fn should_return_empty_collection_when_cubecl_reads_authenticated_empty_tensorpack() {
    // Given: the independently authenticated canonical empty TensorPack v1 known answer.
    let resource_budget = TensorPackResourceBudget::new(KNOWN_EMPTY_WIRE.len() as u64, 0, 0);

    // When: the CubeCL package invokes its exact shared-family read operation export.
    let observed = read_tensor_pack(KNOWN_EMPTY_WIRE, KNOWN_EMPTY_SHA256, resource_budget);

    // Then: authentication and canonical parsing produce the sole empty semantic value.
    assert_eq!(observed, Ok(Vec::new()));
}
