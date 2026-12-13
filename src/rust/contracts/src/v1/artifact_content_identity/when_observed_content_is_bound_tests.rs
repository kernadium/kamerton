//! Immutable actual-byte identity and exact equality controls shared by every Rust consumer.

use super::{ArtifactContentIdentity, ArtifactContentObservation};

#[test]
fn should_preserve_expected_identity_when_actual_content_differs() {
    // Given: retained expected bytes under one exact representation.
    let expected = ArtifactContentIdentity::for_bytes(
        "scalar_conversion",
        "kamerton:engine_protocol:1.0",
        "application/octet-stream",
        &[1, 2],
    );
    // When: the same answer and a changed answer are bound through the shared value owner.
    let clean = ArtifactContentObservation::new(expected.clone(), vec![1, 2]);
    let changed = ArtifactContentObservation::new(expected.clone(), vec![1, 3]);
    // Then: actual bytes and their distinct identity survive without changing the expected key.
    assert!(clean.is_exact());
    assert!(!changed.is_exact());
    assert_eq!(changed.expected(), &expected);
    assert_eq!(changed.bytes(), [1, 3]);
    assert_ne!(changed.expected(), changed.observed());
    assert_eq!(
        changed.observed().sha256.as_ref(),
        kamerton_cryptography::sha256_hex(changed.bytes())
    );
}
