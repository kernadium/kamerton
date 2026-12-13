//! Consumer proof for the shared Rust-family TensorPack write operation.

use super::{TensorPackResourceBudget, hash_tensor_pack, read_tensor_pack, write_tensor_pack};

const KNOWN_EMPTY_WIRE: &[u8; 32] = b"kamerton_tpk\0\0\0\0\x01\0\0\0\0\0\0\0\x40\0\0\0\0\0\0\0";
const KNOWN_EMPTY_SHA256: &str = "716db4bc4e22d394eaffedb56e8bb9ec2140f8248a0284a89f9e24268410e863";

#[test]
fn should_round_trip_exact_frozen_bytes_when_cubecl_writes_empty_tensorpack() {
    // Given: the sole empty TensorPack semantic value.

    // When: rust_cubecl writes through the shared codec and rereads the authenticated result.
    let observed = write_tensor_pack(Vec::new()).and_then(|bytes| {
        let digest = hash_tensor_pack(&bytes);
        let budget = TensorPackResourceBudget::new(bytes.len() as u64, 0, 0);
        read_tensor_pack(&bytes, &digest, budget).map(|records| (bytes, digest, records))
    });

    // Then: the exact frozen wire and digest round-trip without inventing an rust_cubecl codec.
    assert_eq!(
        observed,
        Ok((
            KNOWN_EMPTY_WIRE.to_vec(),
            String::from(KNOWN_EMPTY_SHA256),
            Vec::new(),
        ))
    );
}
