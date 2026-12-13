//! Behavior tests for the shared optimizer checkpoint envelope and its zero-copy views.

use std::error::Error;

use super::{OptimizerStateDump, OptimizerStateDumpParts, OptimizerStateLoadArtifacts};

// Three distinct members and their SHA-256 answers. The first two are the FIPS 180-2 SHA-256
// examples; the third is the standard's 896-bit SHA-384/SHA-512 example message.
const DESCRIPTOR: &[u8] = b"abc";
const DESCRIPTOR_SHA256: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
const STATE_TENSORPACK: &[u8] = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
const STATE_TENSORPACK_SHA256: &str =
    "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";
const LEDGER: &[u8] = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
const LEDGER_SHA256: &str = "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1";

fn packaged() -> Result<OptimizerStateDump, Box<dyn Error>> {
    Ok(OptimizerStateDump::from_owned(
        DESCRIPTOR.to_vec(),
        STATE_TENSORPACK.to_vec(),
        LEDGER.to_vec(),
    )?)
}

fn member_addresses(dump: &OptimizerStateDump) -> [*const u8; 3] {
    [
        dump.descriptor_bytes().as_ptr(),
        dump.state_tensorpack_bytes().as_ptr(),
        dump.neuron_reset_ledger_bytes().as_ptr(),
    ]
}

#[test]
fn should_derive_every_identity_from_the_exact_bytes_when_owned_members_are_packaged()
-> Result<(), Box<dyn Error>> {
    // Given: three distinct canonical members with independently published SHA-256 answers.
    // When: the shared envelope packages the owned members.
    let dump = packaged()?;

    // Then: the members stay exact and each identity is the lowercase digest of its own bytes.
    assert_eq!(
        [
            dump.descriptor_bytes(),
            dump.state_tensorpack_bytes(),
            dump.neuron_reset_ledger_bytes()
        ],
        [DESCRIPTOR, STATE_TENSORPACK, LEDGER]
    );
    assert_eq!(dump.descriptor_byte_count(), 3);
    assert_eq!(
        [
            dump.descriptor_sha256(),
            dump.state_tensorpack_sha256(),
            dump.neuron_reset_ledger_sha256()
        ],
        [DESCRIPTOR_SHA256, STATE_TENSORPACK_SHA256, LEDGER_SHA256]
    );
    Ok(())
}

#[test]
fn should_equal_the_hashing_constructor_when_member_digests_are_reused()
-> Result<(), Box<dyn Error>> {
    // Given: member digests computed once while the members were serialized.
    let reused = OptimizerStateDump::from_owned_with_member_sha256s(
        DESCRIPTOR.to_vec(),
        STATE_TENSORPACK.to_vec(),
        LEDGER.to_vec(),
        STATE_TENSORPACK_SHA256.to_owned(),
        LEDGER_SHA256.to_owned(),
    )?;

    // When: the same members are packaged by hashing them again.
    let hashed = packaged()?;

    // Then: both envelopes are identical, including the descriptor identity both paths derive.
    assert_eq!(reused, hashed);
    assert_eq!(reused.descriptor_sha256(), DESCRIPTOR_SHA256);
    Ok(())
}

#[test]
fn should_lend_the_owned_members_without_copying_when_load_artifacts_are_borrowed()
-> Result<(), Box<dyn Error>> {
    // Given: one packaged checkpoint.
    let dump = packaged()?;

    // When: the authenticated load boundary borrows it.
    let artifacts: OptimizerStateLoadArtifacts<'_> = dump.as_load_artifacts();

    // Then: every view aliases the owned bytes and carries the outer identity unchanged.
    assert_eq!(
        [
            artifacts.descriptor_bytes().as_ptr(),
            artifacts.state_tensorpack_bytes().as_ptr(),
            artifacts.neuron_reset_ledger_bytes().as_ptr()
        ],
        member_addresses(&dump)
    );
    assert_eq!(
        [
            artifacts.descriptor_bytes(),
            artifacts.state_tensorpack_bytes(),
            artifacts.neuron_reset_ledger_bytes()
        ],
        [DESCRIPTOR, STATE_TENSORPACK, LEDGER]
    );
    assert_eq!(artifacts.descriptor_byte_count(), 3);
    assert_eq!(artifacts.descriptor_sha256(), DESCRIPTOR_SHA256);
    Ok(())
}

#[test]
fn should_move_members_and_identities_out_without_copying_when_the_dump_is_split()
-> Result<(), Box<dyn Error>> {
    // Given: two packaged checkpoints and the heap addresses of their members.
    let (first, second) = (packaged()?, packaged()?);
    let (first_addresses, second_addresses) = (member_addresses(&first), member_addresses(&second));

    // When: one is split into its members and the other into members with their digests.
    let (descriptor, state, ledger, byte_count, descriptor_sha256) = first.into_parts();
    let parts = second.into_parts_with_member_sha256s();

    // Then: the same allocations move out together with the identities derived at packaging.
    assert_eq!(
        [descriptor.as_ptr(), state.as_ptr(), ledger.as_ptr()],
        first_addresses
    );
    assert_eq!(
        [descriptor.as_slice(), state.as_slice(), ledger.as_slice()],
        [DESCRIPTOR, STATE_TENSORPACK, LEDGER]
    );
    assert_eq!(
        (byte_count, descriptor_sha256.as_str()),
        (3, DESCRIPTOR_SHA256)
    );
    assert_eq!(
        [
            parts.descriptor_bytes.as_ptr(),
            parts.state_tensorpack_bytes.as_ptr(),
            parts.neuron_reset_ledger_bytes.as_ptr()
        ],
        second_addresses
    );
    let expected = OptimizerStateDumpParts {
        descriptor_bytes: DESCRIPTOR.to_vec(),
        state_tensorpack_bytes: STATE_TENSORPACK.to_vec(),
        neuron_reset_ledger_bytes: LEDGER.to_vec(),
        descriptor_byte_count: 3,
        descriptor_sha256: DESCRIPTOR_SHA256.to_owned(),
        state_tensorpack_sha256: STATE_TENSORPACK_SHA256.to_owned(),
        neuron_reset_ledger_sha256: LEDGER_SHA256.to_owned(),
    };
    assert_eq!(parts, expected);
    Ok(())
}
