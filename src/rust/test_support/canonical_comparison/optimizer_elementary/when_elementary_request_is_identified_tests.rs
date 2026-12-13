// Through the public re-export, the path every consuming engine test uses.
use super::super::{
    compare_optimizer_elementary_with_interpreter, optimizer_elementary_request_sha256,
};
use kamerton_contracts::v1::{ProtocolJsonValue, parse_json};

#[test]
fn should_refuse_elementary_observation_without_an_interpreter() -> Result<(), String> {
    // Given: a regular Cargo manifest cannot also be a directory containing an interpreter.
    let absent =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml/not-an-interpreter");
    let null_manifest = parse_json(b"null").map_err(|error| error.to_string())?;
    // When: the existing authenticated transport receives that impossible interpreter path.
    let refused =
        compare_optimizer_elementary_with_interpreter(&null_manifest, "bf16", 1, &[], &absent);
    // Then: it refuses before source/fixture access or reference arithmetic can run.
    assert_eq!(
        refused.err(),
        Some("locked repository interpreter is absent; use the existing bootstrap".into())
    );
    Ok(())
}

#[test]
fn should_give_another_identity_when_one_observed_bit_or_the_question_differs() -> Result<(), String>
{
    // Given: one observed row and the same row with its result's lowest bit planted.
    let manifest = ProtocolJsonValue::String("manifest".into());
    let observed = br#"[["layer.weight","root_second.sqrt",["40800000"],"40000000",1]]"#;
    let planted = br#"[["layer.weight","root_second.sqrt",["40800000"],"40000001",1]]"#;
    // When: the same question is identified twice, and each part of it is changed alone.
    let identity = optimizer_elementary_request_sha256(&manifest, "bf16", 1, observed)?;
    let repeated = optimizer_elementary_request_sha256(&manifest, "bf16", 1, observed)?;
    let changed = [
        optimizer_elementary_request_sha256(&manifest, "bf16", 1, planted)?,
        optimizer_elementary_request_sha256(&manifest, "bf16", 2, observed)?,
        optimizer_elementary_request_sha256(&manifest, "fp32", 1, observed)?,
        optimizer_elementary_request_sha256(&ProtocolJsonValue::Null, "bf16", 1, observed)?,
    ];
    // Then: only the identical question keeps the identity a run may reuse a verdict under.
    assert_eq!(identity, repeated);
    assert!(changed.iter().all(|other| *other != identity));
    Ok(())
}
