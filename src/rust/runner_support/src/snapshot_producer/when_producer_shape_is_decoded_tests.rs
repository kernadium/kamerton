//! Closed shape controls; deliberately synthetic facts never attest the running test executable.

use super::SnapshotProducerRecord;
use kamerton_contracts::v1::{
    ProtocolJsonValue, SnapshotProducerValues, canonicalize_protocol_json, parse_json,
    project_snapshot_producer,
    snapshot_json::{array, object, string},
};
use std::error::Error;

fn fixture() -> ProtocolJsonValue {
    project_snapshot_producer(SnapshotProducerValues {
        implementation: object(vec![
            ("projection_id", string("rust")),
            ("family_id", string("unselected")),
            ("engine_id", ProtocolJsonValue::Null),
            ("registered", ProtocolJsonValue::Boolean(false)),
        ]),
        commit: Some(&"a".repeat(40)),
        tree: &"b".repeat(40),
        roots: &["engine-owned-root"],
        toolchain: array([object(vec![
            ("name", string("rustc")),
            ("version", string("captured")),
        ])]),
        lock_sha256: &"c".repeat(64),
        executable: "engine-owned-binary",
        executable_sha256: &"d".repeat(64),
    })
}

#[test]
fn should_decode_explicit_facts_without_selecting_or_replacing_the_engine()
-> Result<(), Box<dyn Error>> {
    // Given: a structurally complete but deliberately unselected implementation.
    // When: the closed producer representation decodes the supplied synthetic facts.
    let facts = SnapshotProducerRecord::decode(&fixture())?;
    // Then: source/versions/files remain producer facts, with engine admission still required.
    assert_eq!(facts.commit.as_deref(), Some("a".repeat(40).as_str()));
    assert_eq!(facts.toolchain[0].version.as_ref(), "captured");
    assert_eq!(facts.build_artifact.path.as_ref(), "engine-owned-binary");
    assert_eq!(facts.roots[0].as_ref(), "engine-owned-root");
    Ok(())
}

#[test]
fn should_refuse_malformed_closed_source_toolchain_and_file_facts() -> Result<(), Box<dyn Error>> {
    // Given: independent byte mutations of the complete synthetic metadata value.
    let text = String::from_utf8(canonicalize_protocol_json(&fixture())?)?;
    // When: each mutation changes one closed source/toolchain/file fact.
    // Then: every changed encoding refuses rather than becoming an engine comparison.
    for changed in [
        text.replace(&"a".repeat(40), &"0".repeat(40)),
        text.replace("\"version\":\"captured\"", "\"version\":\"\""),
        text.replace("\"registered\":false", "\"registered\":null"),
        text.replace(&"c".repeat(64), "invalid"),
        text.replace("\"absence_reason\":null", "\"absence_reason\":\"missing\""),
        text.replacen("{", "{\"unknown\":null,", 1),
    ] {
        assert_ne!(changed, text);
        assert!(SnapshotProducerRecord::decode(&parse_json(changed.as_bytes())?).is_err());
    }
    Ok(())
}
