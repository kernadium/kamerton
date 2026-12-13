//! Original byte authority is path/verb-independent but target-sensitive before rounding.

use kamerton_contracts::v1::{ArtifactReference, EngineRequest, EngineRequestValues};
use std::error::Error;

fn identity(path: &str, target_sha: &str, verb: &str) -> Result<String, Box<dyn Error>> {
    let base = crate::process::forward::when_forward_is_admitted_tests::request(
        crate::process::forward::when_forward_is_admitted_tests::ForwardPresence {
            loss: true,
            target: true,
            scalar: false,
        },
        false,
    )?;
    let inputs = base
        .inputs()
        .iter()
        .map(|input| {
            ArtifactReference::new(
                input.name().into(),
                input.contract_id().into(),
                input.media_type().into(),
                format!("{path}/{}", input.name()).into(),
                input.byte_count().into(),
                if input.name() == "target" {
                    target_sha.into()
                } else {
                    input.sha256().into()
                },
            )
        })
        .collect::<Vec<_>>();
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "unrelated-request-name".into(),
        verb: verb.into(),
        output_directory: "other-output".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: inputs.into(),
        expected_outputs: Box::new([]),
    });
    super::of(&request, ("input", "target")).map_err(|error| error.1.into())
}

#[test]
fn should_bind_original_target_content_without_binding_request_paths_or_verb()
-> Result<(), Box<dyn Error>> {
    // Given: one composed backward/update transaction under two ordinary command boundaries.
    let before = identity("original", &"a".repeat(64), "backward")?;
    // When: relocate the request, change its verb, or replace the original target content.
    let relocated = identity("relocated", &"a".repeat(64), "train-step")?;
    let changed = identity("original", &"b".repeat(64), "backward")?;
    // Then: only a content change alters the original batch authority.
    assert_eq!(before, relocated);
    assert_ne!(before, changed);
    Ok(())
}
