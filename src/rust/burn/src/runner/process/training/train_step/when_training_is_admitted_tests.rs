//! CPU-only ordinary training admission; no successful native execution is implied.

use super::admit;
use crate::process::when_ordinary_boundary_is_admitted_tests::optimizer_base_request;
#[cfg(feature = "rocm")]
use crate::process::when_ordinary_boundary_is_admitted_tests::{Fixture, with_inputs};
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, EngineRequestValues, OutputDeclaration,
};
use std::error::Error;

pub(in crate::process) fn request(
    omitted: &str,
    diagnostic: (bool, bool),
) -> Result<EngineRequest, Box<dyn Error>> {
    let (base, configuration) = optimizer_base_request()?;
    let mut inputs = vec![];
    for role in [
        "parameters",
        "input",
        "target",
        "optimizer_state_tensorpack",
        "optimizer_state",
        "neuron_reset_ledger",
        "initialization_record",
        "freeze_selection",
        "diagnostic_capture_selection",
    ] {
        if role == omitted || (role == "diagnostic_capture_selection" && !diagnostic.0) {
            continue;
        }
        let (contract, media) = representation(role);
        inputs.push(ArtifactReference::new(
            role.into(),
            contract.into(),
            media.into(),
            role.into(),
            "2".into(),
            kamerton_cryptography::sha256_hex(b"{}").into(),
        ));
    }
    let mut outputs = vec![];
    for role in [
        "gradient_snapshot",
        "next_optimizer_state",
        "next_parameters",
        "output",
        "backward_output",
        "next_optimizer_state_tensorpack",
        "next_neuron_reset_ledger",
        "diagnostic_capture",
    ] {
        if role == omitted || (role == "diagnostic_capture" && !diagnostic.1) {
            continue;
        }
        let (contract, media) = representation(role);
        outputs.push(OutputDeclaration::new(
            role.into(),
            contract.into(),
            media.into(),
            format!("out/{role}").into(),
        ));
    }
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "train-one".into(),
        verb: "train-step".into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration,
        inputs: inputs.into(),
        expected_outputs: outputs.into(),
    }))
}

fn representation(role: &str) -> (&'static str, &'static str) {
    match role {
        "optimizer_state"
        | "neuron_reset_ledger"
        | "next_optimizer_state"
        | "next_neuron_reset_ledger" => ("kamerton:optimizer_state:1.0", "application/json"),
        "initialization_record" => ("kamerton:initialization:1.0", "application/json"),
        "freeze_selection" | "diagnostic_capture_selection" => {
            ("kamerton:engine_protocol:1.0", "application/json")
        }
        _ => (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
    }
}

#[test]
fn should_require_every_training_source_and_publish_the_seven_declared_outputs()
-> Result<(), Box<dyn Error>> {
    // Given: valid training configuration and a deliberately nondefault declaration order.
    let valid = request("", (false, false))?;
    assert!(admit(&valid).is_ok());
    assert_eq!(valid.expected_outputs()[0].name(), "gradient_snapshot");
    // When: omit each mandatory input or output before native state construction.
    for role in valid
        .inputs()
        .iter()
        .map(ArtifactReference::name)
        .chain(valid.expected_outputs().iter().map(OutputDeclaration::name))
    {
        let observed = admit(&request(role, (false, false))?).is_err();
        // Then: every omitted role refuses admission.
        assert!(observed, "{role}");
    }
    Ok(())
}

#[rstest::rstest]
#[case::neither(false, false)]
#[case::selection_only(true, false)]
#[case::publication_only(false, true)]
#[case::both(true, true)]
fn should_require_paired_training_diagnostic_selection_and_publication(
    #[case] selected: bool,
    #[case] published: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: one independently named diagnostic selection/publication pair.
    let request = request("", (selected, published))?;
    // When: ordinary training admission checks the pair before state construction.
    let admitted = admit(&request).is_ok();
    // Then: only complete paired states admit.
    assert_eq!(admitted, selected == published);
    Ok(())
}
#[cfg(feature = "rocm")]
#[rstest::rstest]
#[case::missing_field(b"{}".as_slice(), 2)]
#[case::malformed_json(b"{".as_slice(), 4)]
#[case::wrong_field(b"{\"frozen_cohort_ordinals\": []}".as_slice(), 4)]
fn should_refuse_invalid_freeze_before_state_load_and_retain_null_provenance(
    #[case] bytes: &[u8],
    #[case] expected: u8,
) -> Result<(), Box<dyn Error>> {
    // Given: malformed or invalid freeze leaves with their ordinary failure classifications.
    // When: attempt the ordinary training boundary with an invalid authenticated freeze leaf.
    let observed = freeze_refusal(bytes, expected);
    // Then: the helper must observe exact refusal, null provenance and no escaped output.
    observed?;
    Ok(())
}

#[cfg(feature = "rocm")]
fn freeze_refusal(bytes: &[u8], expected: u8) -> Result<(), Box<dyn Error>> {
    // Given: every file authenticates, but the request-local freeze leaf has no required field.
    let request = with_freeze(bytes)?;
    let fixture = Fixture::new()?;
    for input in request.inputs() {
        std::fs::write(
            fixture.0.join(input.path()),
            if input.name() == "freeze_selection" {
                bytes
            } else {
                b"{}"
            },
        )?;
    }
    let invocation = kamerton_runner_support::RunnerInvocation::parse(
        [
            "train-step".into(),
            "--request".into(),
            fixture.0.join("request.json").into_os_string(),
            "--report".into(),
            fixture.0.join("out/report.json").into_os_string(),
        ],
        kamerton_runner_support::is_ordinary_verb,
    )
    .map_err(|error| format!("{error:?}"))?;
    let digest = "b".repeat(64);
    let plan = kamerton_runner_support::ArtifactPublicationPlan::resolve(
        invocation.request_path(),
        invocation.report_path(),
        digest.as_str(),
        &request,
    )
    .map_err(|error| format!("{error:?}"))?;
    // When: the ordinary branch executes (freeze refusal precedes all device work).
    let code = super::execute(&invocation, &request, &digest, &plan);
    // Then: no artifact or authenticated state provenance leaks from admission failure.
    assert_eq!(code, Ok(expected));
    let report = std::fs::read_to_string(fixture.0.join("out/report.json"))?;
    assert!(report.contains("\"source_state_configuration_sha256\":null"));
    assert!(report.contains("\"outputs\":[]"));
    assert!(!fixture.0.join("out/next_parameters").exists());
    Ok(())
}

#[cfg(feature = "rocm")]
fn with_freeze(bytes: &[u8]) -> Result<EngineRequest, Box<dyn Error>> {
    let base = request("", (false, false))?;
    let inputs = base
        .inputs()
        .iter()
        .map(|input| {
            if input.name() != "freeze_selection" {
                return input.clone();
            }
            ArtifactReference::new(
                input.name().into(),
                input.contract_id().into(),
                input.media_type().into(),
                input.path().into(),
                bytes.len().to_string().into(),
                kamerton_cryptography::sha256_hex(bytes).into(),
            )
        })
        .collect::<Vec<_>>();
    Ok(with_inputs(&base, inputs))
}
