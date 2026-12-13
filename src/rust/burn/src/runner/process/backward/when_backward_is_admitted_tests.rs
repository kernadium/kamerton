//! Host-only backward admission and producer-fact refusal controls.

use super::admit;
use crate::process::forward::when_forward_is_admitted_tests::{
    ForwardPresence, request as graph_request,
};
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, EngineRequestValues, OutputDeclaration,
};
use std::error::Error;

pub(in crate::process) fn request(
    loss: bool,
    selection: bool,
    capture: bool,
    omitted: &str,
) -> Result<EngineRequest, Box<dyn Error>> {
    let base = graph_request(
        ForwardPresence {
            loss,
            target: true,
            scalar: false,
        },
        false,
    )?;
    let mut inputs = base
        .inputs()
        .iter()
        .filter(|input| input.name() != omitted)
        .cloned()
        .collect::<Vec<_>>();
    if selection {
        inputs.push(ArtifactReference::new(
            "diagnostic_capture_selection".into(),
            "kamerton:engine_protocol:1.0".into(),
            "application/json".into(),
            "selection.json".into(),
            "2".into(),
            "a".repeat(64).into(),
        ));
    }
    let roles = ["gradient_snapshot", "backward_output", "diagnostic_capture"];
    let outputs = roles
        .into_iter()
        .filter(|role| *role != omitted && (*role != "diagnostic_capture" || capture))
        .map(|role| {
            OutputDeclaration::new(
                role.into(),
                kamerton_tensorpack::CONTRACT_ID.into(),
                kamerton_tensorpack::MEDIA_TYPE.into(),
                format!("out/{role}.tpk").into(),
            )
        })
        .collect::<Vec<_>>();
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "backward-1".into(),
        verb: "backward".into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: inputs.into(),
        expected_outputs: outputs.into(),
    }))
}

#[rstest::rstest]
#[case::parameters("parameters")]
#[case::input("input")]
#[case::target("target")]
#[case::gradient_snapshot("gradient_snapshot")]
#[case::backward_output("backward_output")]
fn should_require_complete_backward_sources_and_both_outputs(
    #[case] role: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a complete loss-bearing graph request with nondefault output order.
    let valid = request(true, false, false, "")?;
    // When: admit the complete ordinary backward request.
    let observed = admit(&valid);
    // Then: it admits, but no required role or loss may disappear.
    assert!(observed.is_ok());
    assert_eq!(valid.expected_outputs()[0].name(), "gradient_snapshot");
    assert!(admit(&request(false, false, false, "")?).is_err());
    assert!(
        admit(&request(true, false, false, role)?).is_err(),
        "{role}"
    );
    Ok(())
}

#[rstest::rstest]
#[case::neither(false, false)]
#[case::selection_only(true, false)]
#[case::capture_only(false, true)]
#[case::both(true, true)]
fn should_recognize_only_paired_diagnostic_capture_without_ignoring_it(
    #[case] selection: bool,
    #[case] capture: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: all combinations of the separately implemented diagnostic variant's two declarations.
    // When: admit this combination of capture declarations.
    let observed = admit(&request(true, selection, capture, "")?).is_ok();
    // Then: shape admission requires pairing, independently of native capture execution.
    assert_eq!(observed, selection == capture);
    Ok(())
}

#[cfg(any(feature = "cpu", feature = "rocm"))]
#[test]
fn should_refuse_missing_source_or_nonshipped_binary_before_native_snapshot_work() {
    use kamerton_runner_support::SourceContext;
    // Given: no source facts, then explicit source facts inside a test binary (not the shipped CLI).
    let source = SourceContext::admit("a".repeat(40), "b".repeat(40));
    assert!(source.is_some());
    // When: request producer evidence from absent facts or this nonshipped test binary.
    let absent = crate::process::snapshot::producer(None, "burn_flex")
        .err()
        .map(|e| e.0);
    let nonshipped = crate::process::snapshot::producer(source.as_ref(), "burn_flex")
        .err()
        .map(|e| e.0);
    // Then: neither can attest an actual producer or invent an executable identity.
    assert_eq!(absent, Some(1));
    assert_eq!(nonshipped, Some(1));
}
