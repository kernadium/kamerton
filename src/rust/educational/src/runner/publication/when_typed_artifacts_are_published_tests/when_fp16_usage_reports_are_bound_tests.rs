//! The shared reporter can describe a refused FP16 request, not execute an unregistered recipe.

use super::*;
use kamerton_contracts::v1::{
    EngineReport, EngineReportValues, EngineRequest, ProtocolError, ProtocolJsonValue,
    request_schema,
};
use rstest::rstest;

#[rstest]
#[case::recipe_usage("none", true)]
#[case::other_unadmitted_usage("dtype", true)]
#[case::unadmitted_reporter("reporter", false)]
#[case::wrong_class("class", false)]
#[case::success_substitution("success", false)]
#[case::foreign_request("identity", false)]
#[case::result_artifact("output", false)]
fn should_bind_only_an_admitted_reporter_when_usage_request_is_unadmitted(
    #[case] mutation: &str,
    #[case] accepted: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a structurally valid unregistered recipe, plus one adjacent guard mutation.
    let directory = TestDirectory::new()?;
    let request = mutated_request(mutation)?;
    let plan = given_plan(&directory, &request)?;
    let report = EngineReport::new(usage_values(&request, mutation)?);
    // When: the engine-bound common publisher authenticates the request and its usage report.
    let observed = publish_artifacts(&plan, &report, Vec::new());
    // Then: neither unregistered resolved identity, success substitution nor result output is allowed.
    assert_eq!(observed.is_ok(), accepted, "{mutation}");
    assert_eq!(
        directory.path().join("outputs/report.json").exists(),
        accepted
    );
    if !accepted {
        assert_code(&observed, ArtifactPublicationErrorCode::OutputSetMismatch);
    }
    Ok(())
}

fn usage_values(
    request: &EngineRequest,
    mutation: &str,
) -> Result<EngineReportValues, Box<dyn Error>> {
    let (status, exit_code) = match mutation {
        "class" => ("failed", 1),
        "success" => ("success", 0),
        _ => ("usage_or_configuration_error", 2),
    };
    let mut values = EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: REQUEST_SHA256.into(),
        verb: request.verb().into(),
        status: status.into(),
        exit_code,
        requested_execution: request.requested_execution().clone(),
        resolved_execution: given_execution(),
        inputs: Box::new([]),
        outputs: Box::new([]),
        refusal: None,
        error: Some(ProtocolError::configuration_usage(
            request,
            "unadmitted recipe",
        )?),
        capabilities: None,
        provenance: given_success_report(request, Vec::new(), None)
            .provenance()
            .clone(),
    };
    match mutation {
        "reporter" => values.resolved_execution = request.requested_execution().clone(),
        "identity" => values.request_sha256 = "b".repeat(64).into(),
        "success" => values.error = None,
        "output" => {
            values.outputs = vec![given_reference(
                &given_output(
                    "result",
                    "kamerton:test_result:1.0",
                    "application/json",
                    "outputs/result.json",
                ),
                b"{}",
            )]
            .into();
        }
        _ => (),
    }
    Ok(values)
}

fn mutated_request(mutation: &str) -> Result<EngineRequest, Box<dyn Error>> {
    let mut values = super::super::super::protocol::dispatch_test_support::valid_request_values(
        "capabilities",
        crate::kernels::EducationalExecutionProfile::Binary32Diagnostic,
    );
    let mut execution = given_execution().to_protocol_json();
    let ProtocolJsonValue::Object(ref mut members) = execution else {
        return Err("execution object absent".into());
    };
    for (name, value) in members {
        match name.as_ref() {
            "compute_dtype" if mutation != "dtype" => {
                *value = ProtocolJsonValue::String("fp16".into())
            }
            "configuration_id" => *value = ProtocolJsonValue::String("unregistered_recipe".into()),
            _ => (),
        }
    }
    values.requested_execution = request_schema::parse_execution(execution)?;
    Ok(EngineRequest::new(values))
}
