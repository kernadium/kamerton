//! Consumer proof for the shared Rust-family TensorPack hash operation.

use super::hash_tensor_pack;

#[test]
fn should_match_known_digest_when_cubecl_consumes_shared_tensorpack_hash() {
    // Given: the standard SHA-256 known-answer payload used by the shared TensorPack facade.
    let payload = b"abc";

    // When: the CubeCL package invokes its exact shared-family operation export.
    let observed = hash_tensor_pack(payload);

    // Then: the lowercase complete-file identity matches the published known answer.
    assert_eq!(
        observed,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}
