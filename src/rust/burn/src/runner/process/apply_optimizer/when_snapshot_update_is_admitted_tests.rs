//! CPU-only ordinary admission/refusal controls, not successful device execution.

use super::admit;
use crate::process::when_ordinary_boundary_is_admitted_tests::optimizer_base_request;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, EngineRequestValues, OutputDeclaration,
};
use std::error::Error;

#[cfg(feature = "rocm")]
mod snapshots;

pub(in crate::process) fn request(
    omit: &str,
    extra: Option<&str>,
) -> Result<EngineRequest, Box<dyn Error>> {
    let (base, configuration) = optimizer_base_request()?;
    let roles = [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
        "freeze_selection",
        "gradient_snapshot",
        "gradient_snapshot_report",
    ];
    let inputs = roles
        .into_iter()
        .chain(extra)
        .filter(|role| *role != omit)
        .map(|role| reference(role, b"{}"))
        .collect::<Vec<_>>();
    let outputs = [
        "next_optimizer_state_tensorpack",
        "next_neuron_reset_ledger",
        "next_parameters",
        "next_optimizer_state",
    ]
    .into_iter()
    .filter(|role| *role != omit)
    .map(|role| {
        let (contract, media) = representation(role);
        OutputDeclaration::new(
            role.into(),
            contract.into(),
            media.into(),
            format!("out/{role}").into(),
        )
    })
    .collect::<Vec<_>>();
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "apply-one".into(),
        verb: "apply-optimizer".into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration,
        inputs: inputs.into(),
        expected_outputs: outputs.into(),
    }))
}

pub(in crate::process) fn reference(role: &str, bytes: &[u8]) -> ArtifactReference {
    let (contract, media) = representation(role);
    ArtifactReference::new(
        role.into(),
        contract.into(),
        media.into(),
        role.into(),
        bytes.len().to_string().into(),
        kamerton_cryptography::sha256_hex(bytes).into(),
    )
}

fn representation(role: &str) -> (&'static str, &'static str) {
    match role {
        "optimizer_state"
        | "neuron_reset_ledger"
        | "next_optimizer_state"
        | "next_neuron_reset_ledger" => ("kamerton:optimizer_state:1.0", "application/json"),
        "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
        "freeze_selection"
        | "reset_selection"
        | "neuron_reset_event"
        | "gradient_snapshot_report"
        | "last_reset_event"
        | "parameter_state_report" => ("kamerton:engine_protocol:1.0", "application/json"),
        _ => (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
    }
}

#[rstest::rstest]
#[case::input("input")]
#[case::target("target")]
#[case::parameter_state_report("parameter_state_report")]
#[case::activation_cache("activation_cache")]
fn should_require_closed_snapshot_roles_and_originating_loss_without_batch_inputs(
    #[case] role: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: nondefault output order and nonnull originating workload, without input/target roles.
    let valid = request("", None)?;
    assert!(admit(&valid).is_ok());
    assert!(admit(&request("", Some("last_reset_event"))?).is_ok());
    // When: omit each required snapshot-update role.
    for role in valid
        .inputs()
        .iter()
        .map(ArtifactReference::name)
        .chain(valid.expected_outputs().iter().map(OutputDeclaration::name))
    {
        let observed = admit(&request(role, None)?).is_err();
        // Then: missing roles refuse, as do batch inputs and a second report authority.
        assert!(observed, "{role}");
    }
    assert!(admit(&request("", Some(role))?).is_err(), "{role}");
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_refuse_bad_freeze_before_snapshot_and_state_admission() -> Result<(), Box<dyn Error>> {
    use crate::process::when_ordinary_boundary_is_admitted_tests::Fixture;
    use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation};
    // Given: every file authenticates, but the freeze leaf is semantically invalid.
    let request = request("", None)?;
    let fixture = Fixture::new()?;
    for input in request.inputs() {
        std::fs::write(fixture.0.join(input.path()), b"{}")?;
    }
    let invocation = RunnerInvocation::parse(
        [
            "apply-optimizer".into(),
            "--request".into(),
            fixture.0.join("request.json").into_os_string(),
            "--report".into(),
            fixture.0.join("out/report.json").into_os_string(),
        ],
        kamerton_runner_support::is_ordinary_verb,
    )
    .map_err(|error| format!("{error:?}"))?;
    let digest = "b".repeat(64);
    let plan = ArtifactPublicationPlan::resolve(
        invocation.request_path(),
        invocation.report_path(),
        digest.as_str(),
        &request,
    )
    .map_err(|error| format!("{error:?}"))?;
    // When: the ordinary branch refuses before attempting malformed snapshot or native state.
    assert_eq!(super::execute(&invocation, &request, &digest, &plan), Ok(2));
    // Then: no output artifacts escape and failure provenance cannot claim an admitted source.
    let report = std::fs::read_to_string(fixture.0.join("out/report.json"))?;
    assert!(report.contains("\"source_state_configuration_sha256\":null"));
    assert!(report.contains("\"outputs\":[]"));
    for output in request.expected_outputs() {
        assert!(!fixture.0.join(output.path()).exists());
    }
    Ok(())
}
