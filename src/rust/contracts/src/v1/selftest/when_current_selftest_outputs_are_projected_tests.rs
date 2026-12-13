//! Selected selftest identity and representation controls; no numerical verdict or public activation.

use super::{SelftestReportRow, field, project_row};
use crate::v1::{
    ArtifactContentIdentity, ArtifactContentObservation, ENGINE_PROTOCOL_CONTRACT_ID,
    ProtocolJsonValue,
    snapshot_json::{object, string},
};
use kamerton_cryptography::sha256_hex;

const OUTPUTS: [(&str, &str, &str, &str); 4] = [
    (
        "dtype_scalar_conversion_kat",
        "scalar_conversion",
        ENGINE_PROTOCOL_CONTRACT_ID,
        "application/octet-stream",
    ),
    (
        "initialization_kat",
        "initial_parameters",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    ),
    (
        "normal_random_numbers_kat",
        "normal_random_numbers",
        ENGINE_PROTOCOL_CONTRACT_ID,
        "application/octet-stream",
    ),
    (
        "random_permutation_kat",
        "random_permutation",
        ENGINE_PROTOCOL_CONTRACT_ID,
        "application/octet-stream",
    ),
];

#[test]
fn should_project_one_closed_current_identity_for_each_exact_common_row() -> Result<(), String> {
    // Given: selected full-word output triples and independently supplied expected bytes.
    for (fixture, name, contract, media) in OUTPUTS {
        let expected = ArtifactContentIdentity::for_bytes(name, contract, media, b"retained");
        let outputs = [ArtifactContentObservation::new(
            expected.clone(),
            b"retained".to_vec(),
        )];
        let declaration = declaration(fixture, &expected.sha256);
        // When: the existing prepared projection receives one exact observed stream.
        let (result, passed) = project_row(SelftestReportRow {
            declaration: &declaration,
            outputs: &outputs,
            numerical_evidence: vec![],
        })?;
        // Then: both five-field objects carry the selected representation, never fixture aliases.
        assert!(passed);
        for member in ["expected_identity", "observed_identity"] {
            let projected = field(&result, member)?;
            assert_eq!(
                projected
                    .object_members()
                    .ok_or("identity is not an object")?
                    .len(),
                5
            );
            assert_eq!(
                ArtifactContentIdentity::decode(projected),
                Some(expected.clone())
            );
        }
    }
    Ok(())
}

#[test]
fn should_refuse_wrong_common_triples_even_when_expected_and_observed_bytes_match() {
    // Given: one current exact row and byte-identical output observations.
    let declaration = declaration("normal_random_numbers_kat", &sha256_hex(b"retained"));
    for (name, contract, media) in [
        (
            "normal_random_numbers_kat",
            ENGINE_PROTOCOL_CONTRACT_ID,
            "application/octet-stream",
        ),
        (
            "normal_random_numbers",
            "kamerton:foreign:1.0",
            "application/octet-stream",
        ),
        (
            "normal_random_numbers",
            ENGINE_PROTOCOL_CONTRACT_ID,
            "application/json",
        ),
    ] {
        let outputs = [ArtifactContentObservation::new(
            ArtifactContentIdentity::for_bytes(name, contract, media, b"retained"),
            b"retained".to_vec(),
        )];
        assert!(outputs[0].is_exact());
        // When: only the governed semantic name, contract or media representation is substituted.
        let result = project_row(SelftestReportRow {
            declaration: &declaration,
            outputs: &outputs,
            numerical_evidence: vec![],
        });
        // Then: matching digests cannot authorize a different output triple.
        assert!(result.is_err());
    }
}

#[test]
fn should_refuse_unregistered_fixture_labels_without_a_compatibility_reader() {
    // Given: unchanged actual bytes and the selected full-word output representation.
    let outputs = [ArtifactContentObservation::new(
        ArtifactContentIdentity::for_bytes(
            "normal_random_numbers",
            ENGINE_PROTOCOL_CONTRACT_ID,
            "application/octet-stream",
            b"retained",
        ),
        b"retained".to_vec(),
    )];
    for fixture in ["unknown_fixture_a", "unknown_fixture_b"] {
        let declaration = declaration(fixture, &sha256_hex(b"retained"));
        // When: an unregistered fixture label is submitted to the current prepared projection.
        let result = project_row(SelftestReportRow {
            declaration: &declaration,
            outputs: &outputs,
            numerical_evidence: vec![],
        });
        // Then: retained evidence cannot activate an unregistered fixture label.
        assert!(result.is_err());
    }
}

fn declaration(fixture: &str, expected_sha256: &str) -> ProtocolJsonValue {
    object(vec![
        ("fixture_id", string(fixture)),
        ("purpose", string(fixture)),
        (
            "comparison",
            object(vec![
                ("kind", string("exact_bytes")),
                ("expected_sha256", string(expected_sha256)),
            ]),
        ),
    ])
}
