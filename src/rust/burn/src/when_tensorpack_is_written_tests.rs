//! Consumer proof for the shared Rust-family TensorPack write operation.

use kamerton_tensorpack::test_support::{KNOWN_SHA256, KNOWN_WIRE};

use super::{TensorPackResourceBudget, hash_tensor_pack, read_tensor_pack, write_tensor_pack};

#[test]
fn should_reproduce_authenticated_bytes_when_burn_writes_tensorpack() {
    // Given: the independently frozen one-record TensorPack and its exact digest.
    let budget = TensorPackResourceBudget::new(KNOWN_WIRE.len() as u64, 1, 3);

    // When: Burn reads, writes, hashes, and rereads through its shared-family exports.
    let observed = read_tensor_pack(&KNOWN_WIRE, KNOWN_SHA256, budget).and_then(|records| {
        write_tensor_pack(records).and_then(|bytes| {
            let digest = hash_tensor_pack(&bytes);
            let reread_budget = TensorPackResourceBudget::new(bytes.len() as u64, 1, 3);
            read_tensor_pack(&bytes, &digest, reread_budget)
                .map(|reread| (bytes, digest, reread.len()))
        })
    });

    // Then: every canonical byte and the authenticated one-record inventory survive the cycle.
    assert_eq!(
        observed,
        Ok((KNOWN_WIRE.to_vec(), String::from(KNOWN_SHA256), 1))
    );
}
