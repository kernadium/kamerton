//! CPU-only reset envelope and selection controls; no reset material is fabricated.

use super::{admit, selection};
use crate::process::apply_optimizer::when_snapshot_update_is_admitted_tests::{
    reference, request as apply_request,
};
use crate::process::when_ordinary_boundary_is_admitted_tests::with_inputs;
use kamerton_contracts::v1::{
    EngineRequest, EngineRequestValues, OutputDeclaration, ProtocolJsonValue,
};
use std::error::Error;

pub(in crate::process) fn request(
    omit: &str,
    extra: Option<&str>,
    workload: bool,
) -> Result<EngineRequest, Box<dyn Error>> {
    let base = apply_request("", None)?;
    let mut configuration = base.configuration().clone();
    if !workload {
        let ProtocolJsonValue::Object(fields) = &mut configuration else {
            return Err("configuration absent".into());
        };
        fields
            .iter_mut()
            .find(|(name, _)| name.as_ref() == "workload_configuration")
            .ok_or("workload absent")?
            .1 = ProtocolJsonValue::Null;
    }
    let mut inputs = base
        .inputs()
        .iter()
        .filter(|input| {
            !matches!(
                input.name(),
                "freeze_selection" | "gradient_snapshot" | "gradient_snapshot_report"
            )
        })
        .cloned()
        .collect::<Vec<_>>();
    inputs.push(reference("reset_selection", b"{}"));
    inputs.extend(extra.map(|role| reference(role, b"{}")));
    inputs.retain(|input| input.name() != omit);
    let mut outputs = base.expected_outputs().to_vec();
    outputs.push(OutputDeclaration::new(
        "neuron_reset_event".into(),
        "kamerton:engine_protocol:1.0".into(),
        "application/json".into(),
        "out/neuron_reset_event".into(),
    ));
    outputs.retain(|output| output.name() != omit);
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: "reset-one".into(),
        verb: "reset-neurons".into(),
        output_directory: "out".into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration,
        inputs: inputs.into(),
        expected_outputs: outputs.into(),
    }))
}

#[rstest::rstest]
#[case::last_reset_event("last_reset_event")]
#[case::input("input")]
#[case::target("target")]
#[case::freeze_selection("freeze_selection")]
fn should_require_complete_no_batch_reset_and_paired_history(
    #[case] role: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a six-input, five-output reset with no workload and nondefault output order.
    let valid = request("", None, false)?;
    assert!(admit(&valid).is_ok());
    assert!(admit(&request("", Some("parameter_state_report"), false)?).is_ok());
    // When: omit each member from the complete reset request.
    for role in valid
        .inputs()
        .iter()
        .map(|input| input.name())
        .chain(valid.expected_outputs().iter().map(|output| output.name()))
    {
        let observed = admit(&request(role, None, false)?).is_err();
        // Then: missing members refuse, as do batch inputs and unpaired saved history.
        assert!(observed, "{role}");
    }
    assert!(admit(&request("", Some(role), false)?).is_err(), "{role}");
    assert!(admit(&request("", None, true)?).is_err());
    Ok(())
}

#[rstest::rstest]
#[case::empty_selection(br#"{"selected_coordinates":[]}"#.as_slice())]
#[case::block_range(br#"{"selected_coordinates":[{"block_number":"18446744073709551615","intermediate_index":"0"}]}"#.as_slice())]
#[case::intermediate_range(br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"18446744073709551615"}]}"#.as_slice())]
#[case::duplicate(br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"0"},{"block_number":"0","intermediate_index":"0"}]}"#.as_slice())]
fn should_keep_selection_encoding_distinct_from_semantic_and_model_refusals(
    #[case] invalid: &[u8],
) -> Result<(), Box<dyn Error>> {
    // Given: an admitted reset configuration, before any state/device admission.
    let configuration = admit(&request("", None, false)?).map_err(str::to_owned)?;
    let valid = br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"0"}]}"#;
    assert_eq!(
        selection(valid, &configuration)
            .map_err(|(_, reason)| reason)?
            .len(),
        1
    );
    // When: decode a malformed selection before semantic selection admission.
    let observed = selection(b"not-json", &configuration)
        .err()
        .map(|error| error.0);
    // Then: malformed representation is 4; well-formed invalid selections are 2.
    assert_eq!(observed, Some(4));
    assert_eq!(
        selection(invalid, &configuration)
            .err()
            .map(|error| error.0),
        Some(2)
    );
    Ok(())
}

#[rstest::rstest]
#[case::malformed(b"not-json".as_slice(), 4)]
#[case::empty(br#"{"selected_coordinates":[]}"#.as_slice(), 2)]
#[case::invalid_descriptor(br#"{"selected_coordinates":[{"block_number":"0","intermediate_index":"0"}]}"#.as_slice(), if cfg!(any(feature = "cpu", feature = "rocm")) { 4 } else { 1 })]
fn should_publish_only_failure_without_device_or_synthetic_reset_material(
    #[case] bytes: &[u8],
    #[case] expected: u8,
) -> Result<(), Box<dyn Error>> {
    use crate::process::when_ordinary_boundary_is_admitted_tests::Fixture;
    use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation};
    // Given: every file authenticates but the optimizer descriptor is malformed.
    let request = request_with_selection(bytes)?;
    let fixture = Fixture::new()?;
    for input in request.inputs() {
        std::fs::write(
            fixture.0.join(input.path()),
            if input.name() == "reset_selection" {
                bytes
            } else {
                b"{}"
            },
        )?;
    }
    let invocation = RunnerInvocation::parse(
        [
            "reset-neurons".into(),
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
    // When: selection or descriptor admission refuses before native allocation.
    assert_eq!(
        super::execute(&invocation, &request, &digest, &plan),
        Ok(expected)
    );
    // Then: no admitted state or output is claimed, and no state/device load was needed.
    let report = std::fs::read_to_string(fixture.0.join("out/report.json"))?;
    assert!(report.contains("\"source_state_configuration_sha256\":null"));
    assert!(report.contains("\"outputs\":[]"));
    for output in request.expected_outputs() {
        assert!(!fixture.0.join(output.path()).exists());
    }
    Ok(())
}

fn request_with_selection(bytes: &[u8]) -> Result<EngineRequest, Box<dyn Error>> {
    let base = request("", None, false)?;
    let mut inputs = base.inputs().to_vec();
    *inputs
        .iter_mut()
        .find(|input| input.name() == "reset_selection")
        .ok_or("selection missing")? = reference("reset_selection", bytes);
    Ok(with_inputs(&base, inputs))
}
