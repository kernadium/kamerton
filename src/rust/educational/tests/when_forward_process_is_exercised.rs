//! Black-box ordinary forward and its native process adapter share exact current-contract outcomes.

#[path = "support/when_apply_optimizer_is_exercised.rs"]
mod apply_cases;
#[path = "support/when_backward_is_exercised.rs"]
mod backward_cases;
#[path = "support/backward.rs"]
mod backward_fixture;
#[path = "support/when_cache_authority_is_refused.rs"]
mod cache_authority_cases;
#[path = "support/when_cache_forward_is_exercised.rs"]
mod cache_forward_cases;
#[path = "support/when_cache_is_republished.rs"]
mod cache_republication_cases;
#[path = "support/when_cached_backward_is_exercised.rs"]
mod cached_backward_cases;
#[path = "support/resident/when_cyclic_train_sessions_are_published.rs"]
mod cyclic_train_session_cases;
#[path = "support/forward.rs"]
mod fixture;
#[path = "support/when_later_training_state_is_exercised.rs"]
mod later_state_cases;
#[path = "support/resident/when_ordinary_sessions_are_published.rs"]
mod ordinary_session_cases;
#[path = "support/when_parameter_authority_is_refused.rs"]
mod parameter_authority_cases;
#[path = "support/when_parameter_state_is_adopted.rs"]
mod parameter_state_cases;
#[path = "support/report_mutation.rs"]
mod report_mutation;
#[path = "support/when_reset_is_exercised.rs"]
mod reset_cases;
#[path = "support/reset.rs"]
mod reset_fixture;
#[path = "support/resident/when_resident_sequence_is_executed.rs"]
mod resident_sequence_cases;
#[path = "support/source_context.rs"]
mod source_context;
#[path = "support/when_source_context_is_resolved.rs"]
mod source_context_cases;
#[path = "support/when_state_provenance_is_exercised.rs"]
mod state_provenance_cases;
#[path = "support/when_train_is_exercised.rs"]
mod train_cases;
#[path = "support/train.rs"]
mod train_fixture;
#[path = "support/when_train_step_is_exercised.rs"]
mod train_step_cases;
#[path = "support/training.rs"]
mod training_fixture;

use fixture::{Fixture, binary32_pack, pack, records};
use kamerton_contracts::v1::ElementDataType;
use kamerton_educational::configuration::LossIdentity;
use kamerton_tensorpack::{TensorRecord, encode_tensorpack};
use rstest::rstest;
use std::{error::Error, fs};

#[rstest]
#[case::fp32_output(false, None)]
#[case::bf16_output(true, None)]
#[case::fp32_mse(false, Some(LossIdentity::MeanSquaredError))]
#[case::bf16_mse(true, Some(LossIdentity::MeanSquaredError))]
#[case::fp32_ce(false, Some(LossIdentity::SoftmaxCrossEntropy))]
#[case::bf16_ce(true, Some(LossIdentity::SoftmaxCrossEntropy))]
fn should_publish_exact_native_prediction_and_optional_loss_when_process_executes_forward(
    #[case] bf16: bool,
    #[case] loss: Option<LossIdentity>,
) -> Result<(), Box<dyn Error>> {
    // Given: authenticated ordinary initial parameters and source tensors, with no cache/report role.
    let executable = Fixture::new(bf16, loss)?;
    let native = Fixture::new(bf16, loss)?;
    executable.write()?;
    native.write()?;
    // When: the actual executable and native process adapter execute the same complete request.
    let process = executable.run()?;
    let native_code = native.native_run();
    // Then: exit, exact TensorPacks, reports and the no-snapshot provenance agree without tolerance claims.
    assert_eq!(process.status.code(), Some(0));
    assert_eq!(native_code, 0);
    assert!(process.stdout.is_empty() && process.stderr.is_empty());
    let output = fs::read(executable.root.join("outputs/output.tensorpack"))?;
    assert_eq!(output, executable.expected_output);
    assert_eq!(
        output,
        fs::read(native.root.join("outputs/output.tensorpack"))?
    );
    assert_eq!(executable.report()?, native.report()?);
    let report = executable.report()?;
    assert!(report.contains("\"status\":\"success\""));
    assert!(report.contains(&kamerton_cryptography::sha256_hex(&output)));
    assert!(report.contains("\"provenance\":{\"selftest\":null,\"snapshots\":[],\"source_state_configuration_sha256\":null,\"train_steps\":[],\"update_evidence\":null}"));
    if let Some(expected) = &executable.expected_loss {
        let loss = fs::read(executable.root.join("outputs/loss.tensorpack"))?;
        assert_eq!(&loss, expected);
        assert_eq!(loss, fs::read(native.root.join("outputs/loss.tensorpack"))?);
        let records = records(&loss)?;
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].name().as_str(), "loss");
        assert!(records[0].dimensions().is_empty());
        assert_eq!(records[0].data_type(), ElementDataType::Binary32);
        assert_eq!(
            executable.output_names()?,
            ["loss.tensorpack", "output.tensorpack", "report.json"]
        );
    } else {
        assert_eq!(
            executable.output_names()?,
            ["output.tensorpack", "report.json"]
        );
    }
    Ok(())
}

#[rstest]
#[case::missing_target("missing_target")]
#[case::missing_loss("missing_loss")]
#[case::null_loss("null_loss")]
#[case::empty_configuration("empty_configuration")]
#[case::unknown_configuration_field("unknown_configuration_field")]
#[case::execution_mismatch("execution_mismatch")]
fn should_publish_usage_without_results_when_forward_configuration_or_inventory_is_invalid(
    #[case] mutation: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one otherwise valid MSE request with a single closed-contract contradiction.
    let mut fixture = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    match mutation {
        "missing_target" => {
            fixture.inputs.remove("target");
        }
        "missing_loss" => fixture.outputs.retain(|name| name != "loss"),
        "null_loss" => {
            fixture.configuration = fixture
                .configuration
                .replace("\"mean_squared_error\"", "null")
        }
        "empty_configuration" => fixture.configuration = "{}".into(),
        "unknown_configuration_field" => {
            fixture.configuration = fixture.configuration.replacen('{', "{\"unknown\":true,", 1)
        }
        "execution_mismatch" => {
            assert!(fixture.requested_execution.contains("cpu_scalar_fp32"));
            fixture.requested_execution = fixture
                .requested_execution
                .replace("cpu_scalar_fp32", "cpu_scalar_bf16")
                .replace("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"bf16\"")
                .replace("\"storage_dtype\":\"fp32\"", "\"storage_dtype\":\"bf16\"")
        }
        _ => return Err("unknown test mutation".into()),
    }
    fixture.write()?;
    // When: the executable admits the closed request before numerical work.
    let process = fixture.run()?;
    // Then: caller configuration is usage, not an execution/capability claim, and no result is published.
    assert_eq!(process.status.code(), Some(2));
    if mutation == "execution_mismatch" {
        assert!(
            fixture
                .report()?
                .contains("configuration and requested execution differ")
        );
    }
    assert!(
        fixture
            .report()?
            .contains("\"status\":\"usage_or_configuration_error\"")
    );
    assert_eq!(fixture.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
#[case::wrong_name("name")]
#[case::wrong_dtype("dtype")]
#[case::wrong_shape("shape")]
#[case::extra_tensor("extra")]
#[case::parameter_inventory("parameters")]
#[case::extra_parameter("extra_parameter")]
#[case::class_index("class_index")]
fn should_classify_valid_container_with_invalid_tensor_semantics_as_usage(
    #[case] mutation: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: authenticated canonical TensorPacks with one wrong role, dtype, shape, inventory or class value.
    let mut fixture = Fixture::new(false, Some(LossIdentity::SoftmaxCrossEntropy))?;
    let mut role = "input";
    let bytes = match mutation {
        "name" => binary32_pack("wrong", &[2, 2], &[1.0; 4])?,
        "dtype" => pack("input", ElementDataType::Unsigned32, &[2, 2], vec![0; 16])?,
        "shape" => binary32_pack("input", &[4], &[1.0; 4])?,
        "extra" => {
            let mut values = records(fixture.inputs.get("input").ok_or("input")?)?;
            values.extend(records(&binary32_pack("extra", &[1], &[0.0])?)?);
            encode_tensorpack(values)?
        }
        "parameters" => {
            role = "parameters";
            let mut values = records(fixture.inputs.get(role).ok_or(role)?)?;
            values.pop();
            encode_tensorpack(values)?
        }
        "extra_parameter" => {
            role = "parameters";
            let mut values = records(fixture.inputs.get(role).ok_or(role)?)?;
            values.extend(records(&binary32_pack("extra", &[1], &[0.0])?)?);
            encode_tensorpack(values)?
        }
        "class_index" => {
            role = "target";
            pack(
                "target",
                ElementDataType::Unsigned32,
                &[2],
                [2_u32, 0]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            )?
        }
        _ => return Err("unknown test mutation".into()),
    };
    fixture.inputs.insert(role.into(), bytes);
    fixture.write()?;
    // When: the process authenticates the container before applying configured tensor semantics.
    let process = fixture.run()?;
    // Then: semantic invalidity has exit 2 and no partial prediction or loss artifact.
    assert_eq!(process.status.code(), Some(2));
    assert!(
        fixture
            .report()?
            .contains("\"status\":\"usage_or_configuration_error\"")
    );
    assert_eq!(fixture.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
#[case::input_nan(false, "input")]
#[case::parameter_infinity(false, "parameters")]
#[case::target_nan(false, "target")]
#[case::fp32_intermediate_overflow(false, "overflow")]
#[case::bf16_store_overflow(true, "overflow")]
fn should_preserve_nonfinite_classification_when_native_and_executable_boundaries_run(
    #[case] bf16: bool,
    #[case] mutation: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: canonical authenticated bytes containing a nonfinite value or producing arithmetic overflow.
    let mut fixture = Fixture::new(bf16, Some(LossIdentity::MeanSquaredError))?;
    let role = if mutation == "overflow" {
        "input"
    } else {
        mutation
    };
    let mut tensor_records = records(fixture.inputs.get(role).ok_or(role)?)?;
    let record = tensor_records.pop().ok_or("record")?;
    let mut payload = record.payload().to_vec();
    let value = match mutation {
        "parameters" => f32::INFINITY,
        "overflow" => f32::MAX,
        _ => f32::NAN,
    };
    payload[..4].copy_from_slice(&value.to_le_bytes());
    tensor_records.push(TensorRecord::new(
        record.name().clone(),
        record.data_type(),
        record.dimensions().to_vec(),
        payload,
    )?);
    fixture
        .inputs
        .insert(role.into(), encode_tensorpack(tensor_records)?);
    fixture.write()?;
    // When: the executable runs actual parameter admission or graph/loss arithmetic.
    let process = fixture.run()?;
    let report = fixture.report()?;
    fs::rename(
        fixture.root.join("outputs/report.json"),
        fixture.root.join("process-report.json"),
    )?;
    let native_code = fixture.native_run();
    // Then: numerical failure remains exit 3, distinct from malformed-container I/O and invalid-shape usage.
    assert_eq!(process.status.code(), Some(3));
    assert_eq!(native_code, 3);
    assert!(report.contains("\"status\":\"non_finite\""));
    assert_eq!(fixture.report()?, report);
    assert_eq!(fixture.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
#[case::unauthenticated(false)]
#[case::authenticated_malformed(true)]
fn should_refuse_authentication_and_container_failures_before_any_result_publication(
    #[case] authenticated: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a request whose input is either digest-corrupt or authenticated malformed TensorPack bytes.
    let mut fixture = Fixture::new(false, None)?;
    let mut corrupt = fixture.inputs.get("input").ok_or("input")?.clone();
    corrupt[0] ^= 1;
    if authenticated {
        fixture.inputs.insert("input".into(), corrupt.clone());
    }
    fixture.write()?;
    if !authenticated {
        fs::write(fixture.root.join("input.tensorpack"), corrupt)?;
    }
    // When: the executable authenticates, then decodes the exact captured bytes.
    let process = fixture.run()?;
    // Then: both return I/O classification; only the reached decoder may emit a failure report.
    assert_eq!(process.status.code(), Some(4));
    if authenticated {
        assert!(
            fixture
                .report()?
                .contains("\"status\":\"io_or_format_error\"")
        );
        assert_eq!(fixture.output_names()?, ["report.json"]);
    } else {
        assert!(fixture.output_names()?.is_empty());
    }
    Ok(())
}

#[test]
fn should_refuse_cache_publication_without_actual_source_binding() -> Result<(), Box<dyn Error>> {
    // Given: a valid cache request at the adapter with no compiled source context.
    let mut fixture = Fixture::new(false, None)?;
    fixture.outputs.push("activation_cache".into());
    // When: the existing unbound adapter requires actual source before retained publication.
    let code = training_fixture::run_unbound_verb(&fixture, "forward")?;
    // Then: source absence is explicit, with no graph-only fallback or fabricated identity.
    assert_eq!(code, 1);
    let report = fixture.report()?;
    assert!(report.contains("\"reason_code\":\"forward_failed_after_admission\""));
    assert!(report.contains("requires orchestration source commit/tree binding"));
    assert!(report.contains("\"refusal\":null"));
    assert_eq!(fixture.output_names()?, ["report.json"]);
    Ok(())
}

#[rstest]
#[case::loss_destination("loss.tensorpack")]
#[case::report_destination("report.json")]
fn should_leave_existing_destination_unchanged_without_partial_output_when_commit_refuses(
    #[case] occupied: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a complete valid output-plus-loss request with one occupied create-once destination.
    let fixture = Fixture::new(false, Some(LossIdentity::MeanSquaredError))?;
    fixture.write()?;
    fs::write(
        fixture.root.join("outputs").join(occupied),
        b"retained original",
    )?;
    // When: the real forward result reaches the existing atomic publication boundary.
    let process = fixture.run()?;
    // Then: no sibling result or replacement report is committed and the existing bytes remain recoverable.
    assert_eq!(process.status.code(), Some(4));
    assert_eq!(fixture.output_names()?, [occupied]);
    assert_eq!(
        fs::read(fixture.root.join("outputs").join(occupied))?,
        b"retained original"
    );
    Ok(())
}
#[path = "support/when_cached_gradient_is_applied.rs"]
mod cached_apply_cases;
