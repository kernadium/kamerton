//! Authenticate the selected request and read the actual published failure report.

use super::super::NON_FINITE_STATUS;
use super::*;
use crate::process::outcome;
use kamerton_runner_support::ArtifactPublicationPlan;

pub(super) fn publish_detected(
    verb: &str,
    failure: parameter_authority::Failure,
) -> Result<(), Box<dyn Error>> {
    let request = request(verb)?;
    let fixture = when_ordinary_boundary_is_admitted_tests::Fixture::new()?;
    let digest = "a".repeat(64);
    let source = (verb != "init").then(|| "c".repeat(64));
    let plan = ArtifactPublicationPlan::resolve(
        fixture.0.join("request.json"),
        fixture.0.join("out/report.json"),
        digest.as_str(),
        &request,
    )
    .map_err(|error| format!("{error:?}"))?;
    assert_eq!(failure.0, 3);
    let result = outcome::state_failure(
        &request,
        &digest,
        &plan,
        failure.0,
        &failure.1,
        source.as_deref(),
    );
    assert_eq!(result, Ok(3));
    let report = parse_json(&std::fs::read(fixture.0.join("out/report.json"))?)?;
    assert_eq!(field(&report, "status"), Some(string(NON_FINITE_STATUS)));
    assert_eq!(field(&report, "exit_code"), Some(Json::Number("3".into())));
    assert_eq!(field(&report, "verb"), Some(string(verb)));
    assert_eq!(field(&report, "outputs"), Some(Json::Array(Box::new([]))));
    let provenance = field(&report, "provenance").ok_or("provenance absent")?;
    assert_eq!(
        field(&provenance, "source_state_configuration_sha256"),
        Some(source.map_or(Json::Null, string))
    );
    for output in request.expected_outputs() {
        assert!(!fixture.0.join(output.path()).exists());
    }
    Ok(())
}

pub(super) fn request(verb: &str) -> Result<EngineRequest, Box<dyn Error>> {
    let base = match verb {
        "train" => train::when_train_is_admitted_tests::request(
            &["step_00000000_input", "step_00000000_target"],
            "",
            None,
        )?,
        "train-step" => train_step::when_training_is_admitted_tests::request("", (false, false))?,
        "apply-optimizer" => {
            apply_optimizer::when_snapshot_update_is_admitted_tests::request("", None)?
        }
        "reset-neurons" => {
            crate::process::reset::when_reset_is_admitted_tests::request("", None, false)?
        }
        "forward" => forward::when_forward_is_admitted_tests::request(
            forward::when_forward_is_admitted_tests::ForwardPresence {
                loss: true,
                target: true,
                scalar: true,
            },
            true,
        )?,
        "backward" => backward::when_backward_is_admitted_tests::request(true, false, false, "")?,
        "dump-activations" | "backward-from-cache" => {
            backward_from_cache::when_cached_backward_is_admitted_tests::request(
                verb == "dump-activations",
                "",
                false,
            )?
        }
        _ => when_ordinary_boundary_is_admitted_tests::base_request("null")?,
    };
    let execution = crate::engine::when_cpu_graph_is_executed_tests::execution("fp32");
    let mut configuration = base.configuration().clone();
    let Json::Object(fields) = &mut configuration else {
        return Err("configuration absent".into());
    };
    let execution_json = execution.to_protocol_json();
    fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "execution_configuration")
        .ok_or("execution absent")?
        .1 = execution_json;
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: base.request_id().into(),
        verb: verb.into(),
        output_directory: base.output_directory().into(),
        requested_execution: execution,
        allow_substitution: false,
        configuration,
        inputs: base.inputs().into(),
        expected_outputs: base.expected_outputs().into(),
    }))
}
