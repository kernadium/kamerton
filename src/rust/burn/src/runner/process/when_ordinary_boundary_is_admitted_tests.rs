//! Host-only request/admission/publication witnesses. No test here binds a device.

use super::{admission, execution, initialization, outcome, run_process};
#[cfg(feature = "rocm")]
use kamerton_contracts::v1::SuccessfulProducerReport;
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, EngineRequestValues, ProtocolJsonValue,
    create_unique_temp_dir, parse_json,
};
use kamerton_cryptography::sha256_hex;
use std::{error::Error, fs, path::PathBuf};

#[cfg(feature = "rocm")]
const EXECUTION: &str = r#"{"accumulation_dtype":"fp32","backend_id":"burn_rocm","compute_dtype":"bf16","configuration_id":"rust_burn_rocm_bf16","device_id":"hip_device_0","engine_id":"rust_burn","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"burn","storage_dtype":"bf16","target_id":"hip"}"#;
#[cfg(not(feature = "rocm"))]
const EXECUTION: &str = r#"{"accumulation_dtype":"fp32","backend_id":"burn_flex","compute_dtype":"bf16","configuration_id":"rust_burn_flex_bf16","device_id":"cpu_host","engine_id":"rust_burn","master_dtype":"fp32","materialization_permission":"forbid","provider_id":"burn","storage_dtype":"bf16","target_id":"cpu"}"#;
const SEED: &[u8] = br#"{"parameter_seed":"0x0000000000000123"}"#;

mod when_verb_admission_is_sequenced_tests;

#[rstest::rstest]
#[case::requested_master("master_dtype", "fp32", false)]
#[case::requested_compute("compute_dtype", "bf16", false)]
#[case::requested_accumulation("accumulation_dtype", "fp32", false)]
#[case::requested_storage("storage_dtype", "bf16", false)]
#[case::configured_master("master_dtype", "fp32", true)]
#[case::configured_compute("compute_dtype", "bf16", true)]
#[case::configured_accumulation("accumulation_dtype", "fp32", true)]
#[case::configured_storage("storage_dtype", "bf16", true)]
fn should_publish_recipe_error_when_any_requested_dtype_is_fp16(
    #[case] field_name: &str,
    #[case] original: &str,
    #[case] configured_only: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a well-formed initialization recipe whose FP16 field is recognized, not offered.
    let fixture = Fixture::new()?;
    let text = if configured_only {
        request(EXECUTION, "null").replacen(
            &format!("\"{field_name}\":\"{original}\""),
            &format!("\"{field_name}\":\"fp16\""),
            1,
        )
    } else {
        request(
            &EXECUTION.replace(
                &format!("\"{field_name}\":\"{original}\""),
                &format!("\"{field_name}\":\"fp16\""),
            ),
            "null",
        )
    };
    // When: the ordinary boundary rejects the recipe before reading its seed or binding a device.
    fs::remove_file(fixture.0.join("seed.json"))?;
    let code = fixture.execute(&text)?;
    let report = String::from_utf8(fs::read(fixture.0.join("out/report.json"))?)?;
    // Then: the fixed exit2 reason, null hardware refusal and empty outputs survive publication.
    assert_eq!(code, 2);
    assert!(report.contains("\"status\":\"usage_or_configuration_error\""));
    assert!(report.contains("\"reason_code\":\"fp16_not_in_training_recipe\""));
    assert!(report.contains("\"refusal\":null"));
    assert!(report.contains("\"outputs\":[]"));
    assert!(report.contains("\"inputs\":[]"));
    assert!(report.contains("\"capabilities\":null"));
    assert!(!report.contains("\"reached_route\":"));
    assert!(!fixture.0.join("out/parameters.tpk").exists());
    Ok(())
}

#[test]
fn should_name_a_reporter_only_for_the_recognized_fp16_usage() -> Result<(), Box<dyn Error>> {
    use kamerton_runner_support::{retained_field as field, retained_text as text};
    // Given: two requests are unadmitted on dtype and configuration identity respectively.
    let dtype_request = Fixture::new()?;
    let other_request = Fixture::new()?;
    let dtype_execution =
        EXECUTION.replace("\"compute_dtype\":\"bf16\"", "\"compute_dtype\":\"fp16\"");
    let execution = parse_json(EXECUTION.as_bytes())?;
    let configuration = text(field(&execution, "configuration_id")?)?;
    let other_execution = EXECUTION.replace(configuration, "unregistered_recipe");
    // When: both are rejected before even opening their missing seed input.
    fs::remove_file(dtype_request.0.join("seed.json"))?;
    fs::remove_file(other_request.0.join("seed.json"))?;
    let codes = [
        dtype_request.execute(&request(&dtype_execution, "null"))?,
        other_request.execute(&request(&other_execution, "null"))?,
    ];
    let dtype_report = parse_json(&fs::read(dtype_request.0.join("out/report.json"))?)?;
    assert!(!other_request.0.join("out/report.json").exists());
    // Then: no reporter or numerical result is invented for the unrelated invalid route.
    assert_eq!(codes, [2, 2]);
    assert_ne!(
        field(&dtype_report, "resolved_execution")?,
        field(&dtype_report, "requested_execution")?
    );
    assert!(!dtype_request.0.join("out/parameters.tpk").exists());
    assert!(!other_request.0.join("out/parameters.tpk").exists());
    Ok(())
}

fn request(execution: &str, workload: &str) -> String {
    kamerton_host_runner::test_support::init_request_json(
        execution,
        "9.5367431640625e-7",
        workload,
        SEED.len(),
        &sha256_hex(SEED),
    )
}

pub(super) fn base_request(workload: &str) -> Result<EngineRequest, Box<dyn Error>> {
    Ok(admission::parse(request(EXECUTION, workload).as_bytes())?.0)
}

/// `base` with the same identity, verb, execution, configuration and outputs, declaring `inputs`
/// and refusing substitution.
pub(super) fn with_inputs(base: &EngineRequest, inputs: Vec<ArtifactReference>) -> EngineRequest {
    EngineRequest::new(EngineRequestValues {
        contract_id: base.contract_id().into(),
        request_id: base.request_id().into(),
        verb: base.verb().into(),
        output_directory: base.output_directory().into(),
        requested_execution: base.requested_execution().clone(),
        allow_substitution: false,
        configuration: base.configuration().clone(),
        inputs: inputs.into(),
        expected_outputs: base.expected_outputs().into(),
    })
}

/// The one-example mean-squared-error base request and its configuration carrying one admitted
/// AdamW32 optimizer, for the state-consuming verbs' request builders.
pub(super) fn optimizer_base_request() -> Result<(EngineRequest, ProtocolJsonValue), Box<dyn Error>>
{
    let base = base_request(r#"{"batch_size":1,"loss_identity":"mean_squared_error"}"#)?;
    let mut configuration = base.configuration().clone();
    let ProtocolJsonValue::Object(fields) = &mut configuration else {
        return Err("configuration absent".into());
    };
    fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "optimizer_configuration")
        .ok_or("optimizer absent")?
        .1 = parse_json(
        br#"{"beta_one":0.5,"beta_two":0.5,"learning_rate":0.125,"optimizer_epsilon":0.125,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0}"#,
    )?;
    Ok((base, configuration))
}

#[test]
fn should_admit_exact_initialization_without_binding_a_device() -> Result<(), Box<dyn Error>> {
    // Given: the complete native route and a null-workload initialization request.
    let (request, _) = admission::parse(request(EXECUTION, "null").as_bytes())?;
    // When: the complete request enters structural and ordinary semantic admission.
    // Then: all joins pass while the nondefault output order remains unchanged.
    assert!(admission::envelope(&request));
    assert!(admission::declarations(&request));
    assert!(execution::offered(request.requested_execution()));
    assert!(initialization::admit(&request).is_ok());
    assert_eq!(
        request.expected_outputs()[0].name(),
        "initialization_record"
    );
    Ok(())
}

#[test]
fn should_refuse_every_changed_execution_field_without_substitution() -> Result<(), Box<dyn Error>>
{
    // Given: each of the eleven fields changed independently to another syntactically valid string.
    let ProtocolJsonValue::Object(fields) = parse_json(EXECUTION.as_bytes())? else {
        return Err("execution fixture is not an object".into());
    };
    for (field, value) in &fields {
        let ProtocolJsonValue::String(value) = value else {
            return Err("execution field not string".into());
        };
        let changed = EXECUTION.replace(
            &format!("\"{field}\":\"{value}\""),
            &format!("\"{field}\":\"other\""),
        );
        // When: each changed identity enters the offered-route admission predicate.
        // Then: admission offers neither an alias nor a CPU/dtype fallback.
        let (request, _) = admission::parse(request(&changed, "null").as_bytes())?;
        assert!(
            !execution::offered(request.requested_execution()),
            "{field}"
        );
    }
    Ok(())
}

#[rstest::rstest]
#[case::non_null_workload(true)]
#[case::foreign_execution(false)]
fn should_refuse_init_workload_and_configured_execution_mismatch(
    #[case] non_null_workload: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a workload-bearing init and a separately mismatched configured execution.
    let text = if non_null_workload {
        request(EXECUTION, r#"{"batch_size":1,"loss_identity":null}"#)
    } else {
        request(EXECUTION, "null").replacen(
            if cfg!(feature = "rocm") {
                "\"device_id\":\"hip_device_0\""
            } else {
                "\"device_id\":\"cpu_host\""
            },
            "\"device_id\":\"other_device\"",
            1,
        )
    };
    // When: each contradictory workload or execution reaches semantic admission.
    // Then: admission refuses before any runtime/state provenance exists.
    let (request, _) = admission::parse(text.as_bytes())?;
    assert!(initialization::admit(&request).is_err());
    Ok(())
}

pub(super) struct Fixture(pub(super) PathBuf);
impl Fixture {
    pub(super) fn new() -> Result<Self, Box<dyn Error>> {
        let path = create_unique_temp_dir("kamerton-burn-boundary")?;
        fs::create_dir(path.join("out"))?;
        fs::write(path.join("seed.json"), SEED)?;
        Ok(Self(path))
    }
    fn invocation(
        &self,
        verb: &str,
    ) -> Result<kamerton_runner_support::RunnerInvocation, Box<dyn Error>> {
        kamerton_runner_support::RunnerInvocation::parse(
            [
                verb.into(),
                "--request".into(),
                self.0.join("request.json").into_os_string(),
                "--report".into(),
                self.0.join("out/report.json").into_os_string(),
            ],
            kamerton_runner_support::is_ordinary_verb,
        )
        .map_err(|error| format!("{error:?}").into())
    }
    fn execute(&self, text: &str) -> Result<u8, Box<dyn Error>> {
        fs::write(self.0.join("request.json"), text)?;
        Ok(run_process([
            "init".into(),
            "--request".into(),
            self.0.join("request.json").into_os_string(),
            "--report".into(),
            self.0.join("out/report.json").into_os_string(),
        ]))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _cleanup = fs::remove_dir_all(&self.0);
    }
}

#[rstest::rstest]
#[case::admission_refusal(true, false, Some(2))]
#[case::authenticated_input_failure(false, false, Some(4))]
#[case::authenticated_input_present(false, true, None)]
fn should_preserve_admission_and_actual_authenticated_input_controls(
    #[case] refused: bool,
    #[case] present: bool,
    #[case] expected: Option<u8>,
) -> Result<(), Box<dyn Error>> {
    // Given: independent admission and input-presence controls at the existing ordinary seams.
    let fixture = Fixture::new()?;
    if !present {
        fs::remove_file(fixture.0.join("seed.json"))?;
    }
    let request = base_request("null")?;
    let invocation = fixture.invocation("init")?;
    let digest = "a".repeat(64);
    let plan = kamerton_runner_support::ArtifactPublicationPlan::resolve(
        invocation.request_path(),
        invocation.report_path(),
        digest.as_str(),
        &request,
    )
    .map_err(|error| format!("{error:?}"))?;
    let admitted = if refused {
        Err("planted admission refusal")
    } else {
        Ok(())
    };
    // When: existing publication and capture functions execute in ordinary admission order.
    let result = outcome::admitted_configuration(&request, &digest, &plan, admitted)
        .and_then(|()| super::application::capture_declared_inputs(&invocation, &request));
    // Then: refused admission precedes IO4, while the positive capture owns the exact bytes.
    match result {
        Ok(authenticated) => {
            assert_eq!(expected, None);
            assert_eq!(authenticated.bytes("initialization_input"), Some(SEED));
        }
        Err(code) => assert_eq!(Some(code), expected),
    }
    assert_eq!(invocation.report_path().exists(), refused);
    Ok(())
}

#[test]
fn should_publish_null_source_provenance_for_pre_device_admission_refusal()
-> Result<(), Box<dyn Error>> {
    // Given: an invalid init workload; the valid seed must not cause runtime construction.
    let fixture = Fixture::new()?;
    // When: the complete ordinary boundary rejects the request.
    assert_eq!(
        fixture.execute(&request(
            EXECUTION,
            r#"{"batch_size":1,"loss_identity":null}"#
        ))?,
        2
    );
    // Then: the structured usage report has all five provenance members and no artifacts.
    let bytes = fs::read(fixture.0.join("out/report.json"))?;
    let text = String::from_utf8(bytes)?;
    assert!(text.contains("\"source_state_configuration_sha256\":null"));
    assert!(text.contains("\"outputs\":[]"));
    assert!(text.contains("\"status\":\"usage_or_configuration_error\""));
    assert!(!fixture.0.join("out/parameters.tpk").exists());
    Ok(())
}

#[test]
fn should_classify_authenticated_malformed_seed_as_four_before_device_binding()
-> Result<(), Box<dyn Error>> {
    // Given: authenticated bytes whose digest/extent match but whose seed spelling is invalid.
    let fixture = Fixture::new()?;
    let bytes = br#"{"parameter_seed":"bad"}"#;
    fs::write(fixture.0.join("seed.json"), bytes)?;
    let text = request(EXECUTION, "null")
        .replace(&sha256_hex(SEED), &sha256_hex(bytes))
        .replace(
            &format!("\"byte_count\":\"{}\"", SEED.len()),
            &format!("\"byte_count\":\"{}\"", bytes.len()),
        );
    // When: reached init consumes the authenticated malformed seed representation.
    // Then: it refuses before device binding and publishes no result or source provenance.
    assert_eq!(fixture.execute(&text)?, 4);
    let report = fs::read_to_string(fixture.0.join("out/report.json"))?;
    assert!(report.contains("\"status\":\"io_or_format_error\""));
    assert!(report.contains("\"source_state_configuration_sha256\":null"));
    assert!(!fixture.0.join("out/parameters.tpk").exists());
    Ok(())
}

#[rstest::rstest]
#[case::unknown_verb_a("unknown-verb-a")]
#[case::unknown_verb_b("unknown-verb-b")]
#[case::unknown_verb_c("unknown-verb-c")]
fn should_refuse_unknown_verbs_and_malformed_request_without_runtime_binding(
    #[case] verb: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: unsupported ordinary verbs and a syntactically malformed request.
    // When: each unsupported verb reaches the ordinary process boundary.
    // Then: none is an alias into any offered route.
    assert_eq!(
        run_process([verb, "--request", "unused", "--report", "unused"].map(Into::into)),
        2
    );
    let fixture = Fixture::new()?;
    assert_eq!(fixture.execute("{")?, 4);
    assert!(!fixture.0.join("out/report.json").exists());
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_publish_declared_order_and_refuse_overwrite_at_host_boundary()
-> Result<(), Box<dyn Error>> {
    // Given: private result bytes in producer order, with declarations in the opposite order.
    let fixture = Fixture::new()?;
    let (request, digest) = admission::parse(request(EXECUTION, "null").as_bytes())?;
    let plan = kamerton_runner_support::ArtifactPublicationPlan::resolve(
        fixture.0.join("request.json"),
        fixture.0.join("out/report.json"),
        digest.as_str(),
        &request,
    )?;
    let products = || {
        vec![
            ("initial_parameters", b"parameter-boundary-witness".to_vec()),
            ("initialization_record", b"record-boundary-witness".to_vec()),
        ]
    };
    // When: publication orders by declarations, not by private construction order.
    assert_eq!(
        outcome::success(&request, &digest, &plan, products()),
        Ok(0)
    );
    let bytes = fs::read(fixture.0.join("out/report.json"))?;
    let report = SuccessfulProducerReport::decode(&bytes).map_err(|error| format!("{error:?}"))?;
    // Then: shared closed decoding preserves exact content and create-once refuses a second write.
    assert_eq!(
        report
            .output("initial_parameters")
            .map(|value| value.sha256()),
        Some(sha256_hex(b"parameter-boundary-witness").as_str())
    );
    assert_eq!(
        outcome::success(&request, &digest, &plan, products()),
        Err(4)
    );
    assert_eq!(fs::read(fixture.0.join("out/report.json"))?, bytes);
    Ok(())
}
