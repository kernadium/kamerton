//! Actual ordinary verb admission precedes missing-file authentication without device binding.

use super::Fixture;
use crate::process::{apply_optimizer, backward_from_cache, reset, train, train_step};
use kamerton_contracts::v1::{
    EngineRequest, EngineRequestValues, ProtocolJsonValue, parse_json,
    snapshot_json::{field, string},
};
use kamerton_runner_support::ArtifactPublicationPlan;
use std::{error::Error, fs};

#[rstest::rstest]
#[case::apply(
    "apply-optimizer",
    "apply-optimizer requires its originating optimizer, workload and loss"
)]
#[case::cache(
    "backward-from-cache",
    "cached backward requires configured workload and loss"
)]
#[case::reset(
    "reset-neurons",
    "reset-neurons requires an optimizer and null workload"
)]
#[case::train(
    "train",
    "training request is invalid: training requires optimizer and workload/loss configuration"
)]
#[case::step("train-step", "train-step requires an optimizer, workload and loss")]
fn should_sequence_each_actual_verb_admission_before_missing_declared_files(
    #[case] verb: &str,
    #[case] reason: &str,
    #[values(false, true)] refused: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: each verb's own complete request builder, with every declared file missing.
    let mut request = request(verb)?;
    if refused {
        request = without_configuration_member(
            &request,
            if verb == "backward-from-cache" {
                "loss_identity"
            } else {
                "optimizer_configuration"
            },
        )?;
    }
    // When: the real execute caller invokes its own admission, not an injected predicate.
    // Then: exact verb refusal publishes exit2 before IO; admitted missing files give IO4.
    assert_execution(
        &request,
        if refused { 2 } else { 4 },
        refused.then_some(reason),
    )
}

#[rstest::rstest]
#[case::apply(
    "apply-optimizer",
    "apply-optimizer requires its originating optimizer, workload and loss"
)]
#[case::train(
    "train",
    "training request is invalid: training requires optimizer and workload/loss configuration"
)]
#[case::step("train-step", "train-step requires an optimizer, workload and loss")]
fn should_refuse_null_optimizer_or_loss_in_each_training_consumer(
    #[case] verb: &str,
    #[case] reason: &str,
    #[values("optimizer_configuration", "loss_identity")] member: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one independently null member of an otherwise admitted training configuration.
    let request = without_configuration_member(&request(verb)?, member)?;
    // When: the actual consumer reaches its existing per-verb configuration predicate.
    // Then: it publishes its own exact refusal, without authenticating or opening a device.
    assert_execution(&request, 2, Some(reason))
}

fn request(verb: &str) -> Result<EngineRequest, Box<dyn Error>> {
    match verb {
        "apply-optimizer" => {
            apply_optimizer::when_snapshot_update_is_admitted_tests::request("", None)
        }
        "backward-from-cache" => {
            backward_from_cache::when_cached_backward_is_admitted_tests::request(false, "", false)
        }
        "reset-neurons" => reset::when_reset_is_admitted_tests::request("", None, false),
        "train" => train::when_train_is_admitted_tests::request(
            &["step_00000000_input", "step_00000000_target"],
            "",
            None,
        ),
        "train-step" => train_step::when_training_is_admitted_tests::request("", (false, false)),
        _ => Err("unknown verb fixture".into()),
    }
}

fn without_configuration_member(
    request: &EngineRequest,
    member: &str,
) -> Result<EngineRequest, Box<dyn Error>> {
    let mut configuration = request.configuration().clone();
    let ProtocolJsonValue::Object(fields) = &mut configuration else {
        return Err("configuration absent".into());
    };
    let value = if member == "loss_identity" {
        let workload = fields
            .iter_mut()
            .find(|(name, _)| name.as_ref() == "workload_configuration")
            .ok_or("workload absent")?;
        let ProtocolJsonValue::Object(fields) = &mut workload.1 else {
            return Err("workload is not an object".into());
        };
        fields.iter_mut().find(|(name, _)| name.as_ref() == member)
    } else {
        fields.iter_mut().find(|(name, _)| name.as_ref() == member)
    };
    value.ok_or("configuration member absent")?.1 = ProtocolJsonValue::Null;
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: request.contract_id().into(),
        request_id: request.request_id().into(),
        verb: request.verb().into(),
        output_directory: request.output_directory().into(),
        requested_execution: request.requested_execution().clone(),
        allow_substitution: request.allow_substitution(),
        configuration,
        inputs: request.inputs().into(),
        expected_outputs: request.expected_outputs().into(),
    }))
}

fn assert_execution(
    request: &EngineRequest,
    code: u8,
    reason: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let fixture = Fixture::new()?;
    assert!(
        request
            .inputs()
            .iter()
            .all(|input| !fixture.0.join(input.path()).exists())
    );
    let invocation = fixture.invocation(request.verb())?;
    let digest = "a".repeat(64);
    let plan = ArtifactPublicationPlan::resolve(
        invocation.request_path(),
        invocation.report_path(),
        digest.as_str(),
        request,
    )
    .map_err(|error| format!("{error:?}"))?;
    let execute = match request.verb() {
        "apply-optimizer" => apply_optimizer::execute,
        "backward-from-cache" => backward_from_cache::execute,
        "reset-neurons" => reset::execute,
        "train" => train::execute,
        "train-step" => train_step::execute,
        _ => return Err("unknown verb fixture".into()),
    };
    assert_eq!(execute(&invocation, request, &digest, &plan), Err(code));
    assert_eq!(invocation.report_path().exists(), reason.is_some());
    if let Some(reason) = reason {
        let report = parse_json(&fs::read(invocation.report_path())?)?;
        let error = field(&report, "error").ok_or("error absent")?;
        assert_eq!(field(&error, "message"), Some(string(reason)));
    }
    assert!(
        request
            .expected_outputs()
            .iter()
            .all(|output| !fixture.0.join(output.path()).exists())
    );
    Ok(())
}
