//! Ordinary initialization input, lineage, and native/process publication behavior.

use super::super::publication::artifact_publication_typed_test_support::TestDirectory;
use super::{
    super::{application::run_process_with_source, json_parser},
    InitializationFailureClass, prepare,
};
use crate::configuration::{AdmittedConfiguration, InitializationRecord};
use crate::test_support::{GRAPH_ONLY, TRAINING, initialization_input};
use kamerton_contracts::v1::OutputDeclaration;
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::{error::Error, ffi::OsString, fs, path::Path};

const INPUT: &[u8] = br#"{"parameter_seed":"0x0000000000000123"}"#;

#[rstest]
#[case::graph_only(false, false)]
#[case::adamw32(true, false)]
#[case::hybrid_q8(true, true)]
fn should_bind_ordinary_lineage_when_initialization_materializes(
    #[case] training: bool,
    #[case] hybrid: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: explicit seed input and a model without an invented workload.
    let configuration = configuration_bytes(training, hybrid);
    let admitted = AdmittedConfiguration::admit(
        &configuration,
        configuration.len() as u64,
        &sha256_hex(&configuration),
    )?;
    let value = json_parser::parse_json(&configuration)?;
    // When: initialization publishes ordinary parameters, optional state, and lineage.
    let product = prepare(&value, &initialization_input(0x123)?, &outputs(training))?;
    let root = sha256_hex(&product.initialization_record);
    let record = InitializationRecord::admit(
        &product.initialization_record,
        product.initialization_record.len() as u64,
        &root,
        admitted.model_configuration(),
    )?;
    // Then: lineage authenticates produced bytes and the fresh training ledger root.
    assert_eq!(record.parameter_seed(), 0x123);
    assert_eq!(
        record.parameter_tensorpack().sha256(),
        sha256_hex(&product.initial_parameters)
    );
    assert_eq!(record.initial_state_tensorpack().is_some(), training);
    assert_eq!(record.serialize()?, product.initialization_record);
    if let Some(state) = product.training {
        let digest = sha256_hex(&state.initial_optimizer_state_tensorpack);
        assert_eq!(
            record
                .initial_state_tensorpack()
                .map(|reference| reference.sha256()),
            Some(digest.as_str())
        );
        assert!(String::from_utf8(state.initial_neuron_reset_ledger)?.contains(&root));
        record.require_training_lineage(admitted.model_configuration(), &root)?;
        assert!(!state.initial_optimizer_state.is_empty());
    }
    Ok(())
}

#[test]
fn should_refuse_workload_when_initialization_has_no_batch() -> Result<(), Box<dyn Error>> {
    // Given: an otherwise valid configuration that includes a batch workload.
    let value = json_parser::parse_json(TRAINING)?;
    // When: initialization admits operation-specific configuration requirements.
    let observed = prepare(&value, &initialization_input(0x123)?, &outputs(true));
    // Then: the request refuses before parameter materialization.
    assert_eq!(
        observed.err().map(|error| error.class()),
        Some(InitializationFailureClass::Authority)
    );
    Ok(())
}

#[rstest]
#[case::graph_only(false, false)]
#[case::training(true, false)]
#[case::graph_only_reversed(false, true)]
#[case::training_reversed(true, true)]
fn should_publish_native_equivalent_outputs_once_when_process_executes_init(
    #[case] training: bool,
    #[case] reversed: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: one bounded request without a case manifest or golden event.
    let directory = TestDirectory::new()?;
    let bytes = request_bytes(training, INPUT, reversed)?;
    fs::write(directory.path().join("initialization-input.json"), INPUT)?;
    fs::write(directory.path().join("request.json"), &bytes)?;
    let request = super::super::parse_request(&bytes)?;
    let native = prepare(
        request.configuration(),
        &initialization_input(0x123)?,
        request.expected_outputs(),
    )?;
    // When: the process publishes the output set, then repeats create-once publication.
    let first = run_process_with_source(process_arguments(directory.path()), None);
    let second = run_process_with_source(process_arguments(directory.path()), None);
    // Then: native/process bytes agree, the report succeeds, and replacement refuses.
    assert_eq!(first, 0);
    assert_eq!(second, 4);
    assert_eq!(
        fs::read(directory.path().join("outputs/initial_parameters"))?,
        native.initial_parameters
    );
    assert_eq!(
        fs::read(directory.path().join("outputs/initialization_record"))?,
        native.initialization_record
    );
    if let Some(state) = native.training {
        assert_eq!(
            fs::read(
                directory
                    .path()
                    .join("outputs/initial_optimizer_state_tensorpack")
            )?,
            state.initial_optimizer_state_tensorpack
        );
        assert_eq!(
            fs::read(directory.path().join("outputs/initial_neuron_reset_ledger"))?,
            state.initial_neuron_reset_ledger
        );
        assert_eq!(
            fs::read(directory.path().join("outputs/initial_optimizer_state"))?,
            state.initial_optimizer_state
        );
    }
    let report = fs::read_to_string(directory.path().join("outputs/report.json"))?;
    assert!(report.contains("\"status\":\"success\""));
    assert_closed_provenance(&report);
    assert!(!report.contains("kamerton:golden:1.0"));
    Ok(())
}

#[test]
fn should_publish_format_failure_when_authenticated_seed_input_is_noncanonical()
-> Result<(), Box<dyn Error>> {
    // Given: declared bytes authenticate, but the input carries trailing whitespace.
    let input = [INPUT, b"\n"].concat();
    let directory = TestDirectory::new()?;
    fs::write(directory.path().join("initialization-input.json"), &input)?;
    fs::write(
        directory.path().join("request.json"),
        request_bytes(false, &input, false)?,
    )?;
    // When: initialization applies the exact seed-input decoder.
    let observed = run_process_with_source(process_arguments(directory.path()), None);
    // Then: exit four and a failure report are visible, with no parameter publication.
    assert_eq!(observed, 4);
    assert!(!directory.path().join("outputs/initial_parameters").exists());
    let report = fs::read_to_string(directory.path().join("outputs/report.json"))?;
    assert!(report.contains("invalid_initialization_input"));
    assert_closed_provenance(&report);
    Ok(())
}

#[rstest]
#[case::engine("engine_id", "rust_cubecl")]
#[case::backend("backend_id", "cubecl_cpu")]
#[case::device("device_id", "another_cpu")]
#[case::configuration("configuration_id", "another_configuration")]
fn should_refuse_init_when_configuration_execution_differs(
    #[case] member: &str,
    #[case] replacement: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: only the configuration execution differs from the admitted requested route.
    let directory = TestDirectory::new()?;
    let bytes = request_bytes(false, INPUT, false)?;
    let request = super::super::parse_request(&bytes)?;
    let original = request
        .configuration()
        .object_members()
        .ok_or("configuration")?;
    let mut configuration = original.to_vec();
    let execution = configuration
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "execution_configuration")
        .ok_or("execution")?;
    let mut members = execution
        .1
        .object_members()
        .ok_or("execution members")?
        .to_vec();
    let field = members
        .iter_mut()
        .find(|(name, _)| name.as_ref() == member)
        .ok_or("field")?;
    field.1 = kamerton_contracts::v1::ProtocolJsonValue::String(replacement.into());
    execution.1 = kamerton_contracts::v1::ProtocolJsonValue::Object(members.into_boxed_slice());
    let mutated = kamerton_contracts::v1::canonicalize_protocol_json(
        &kamerton_contracts::v1::ProtocolJsonValue::Object(configuration.into_boxed_slice()),
    )?;
    let original = kamerton_contracts::v1::canonicalize_protocol_json(request.configuration())?;
    let text = String::from_utf8(bytes)?
        .replace(&String::from_utf8(original)?, &String::from_utf8(mutated)?);
    fs::write(directory.path().join("initialization-input.json"), INPUT)?;
    fs::write(directory.path().join("request.json"), text)?;
    // When: initialization checks its execution authority before materializing parameters.
    let observed = run_process_with_source(process_arguments(directory.path()), None);
    // Then: usage is reported with no output or substituted execution.
    assert_eq!(observed, 2);
    assert!(!directory.path().join("outputs/initial_parameters").exists());
    let report = fs::read_to_string(directory.path().join("outputs/report.json"))?;
    assert!(report.contains("init request shape is invalid"));
    assert_closed_provenance(&report);
    Ok(())
}

fn assert_closed_provenance(report: &str) {
    assert!(report.contains(concat!(
        "\"provenance\":{\"selftest\":null,\"snapshots\":[],",
        "\"source_state_configuration_sha256\":null,\"train_steps\":[],\"update_evidence\":null}"
    )));
}

fn configuration_bytes(training: bool, hybrid: bool) -> Vec<u8> {
    let source = if training { TRAINING } else { GRAPH_ONLY };
    let mut text = String::from_utf8_lossy(source).into_owned();
    for (before, after) in [
        (
            "\"accumulation_dtype\":\"fp64\"",
            "\"accumulation_dtype\":\"fp32\"",
        ),
        ("\"backend_id\":\"none\"", "\"backend_id\":\"cpu_scalar\""),
        ("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"bf16\""),
        ("\"storage_dtype\":\"fp32\"", "\"storage_dtype\":\"bf16\""),
        (
            "scen001_benign_mse_output_bias_bf16",
            "rust_educational_cpu_scalar_bf16",
        ),
        (
            "scen001_adamw32_mse_biasless_fp32",
            "rust_educational_cpu_scalar_bf16",
        ),
        ("\"device_id\":\"none\"", "\"device_id\":\"host_cpu\""),
        (
            "\"engine_id\":\"none\"",
            "\"engine_id\":\"rust_educational\"",
        ),
        (
            "\"materialization_permission\":\"none\"",
            "\"materialization_permission\":\"forbid\"",
        ),
        (
            "\"provider_id\":\"none\"",
            "\"provider_id\":\"project_owned_scalar\"",
        ),
        ("\"target_id\":\"none\"", "\"target_id\":\"cpu\""),
        ("\"block_count\":2", "\"block_count\":1"),
        ("\"input_width\":64", "\"input_width\":1"),
        ("\"model_width\":64", "\"model_width\":1"),
        ("\"intermediate_width\":170", "\"intermediate_width\":1"),
        ("\"output_width\":64", "\"output_width\":1"),
        (
            "\"workload_configuration\":{\"batch_size\":4,\"loss_identity\":\"mean_squared_error\"}",
            "\"workload_configuration\":null",
        ),
    ] {
        text = text.replace(before, after);
    }
    if hybrid {
        text = text.replace(
            "\"optimizer_variant\":\"adamw32\"",
            "\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\"",
        );
    }
    text.into_bytes()
}

fn outputs(training: bool) -> Vec<OutputDeclaration> {
    let mut rows = vec![
        (
            "initial_parameters",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
        ),
        (
            "initialization_record",
            "kamerton:initialization:1.0",
            "application/json",
        ),
    ];
    if training {
        rows.extend([
            (
                "initial_optimizer_state_tensorpack",
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
            ),
            (
                "initial_neuron_reset_ledger",
                "kamerton:optimizer_state:1.0",
                "application/json",
            ),
            (
                "initial_optimizer_state",
                "kamerton:optimizer_state:1.0",
                "application/json",
            ),
        ]);
    }
    rows.into_iter()
        .map(|(name, contract, media)| {
            OutputDeclaration::new(
                name.into(),
                contract.into(),
                media.into(),
                format!("outputs/{name}").into(),
            )
        })
        .collect()
}

fn request_bytes(training: bool, input: &[u8], reversed: bool) -> Result<Vec<u8>, Box<dyn Error>> {
    let configuration = String::from_utf8(configuration_bytes(training, false))?;
    let mut declarations = outputs(training);
    if reversed {
        declarations.reverse();
    }
    let declarations = declarations
        .iter()
        .map(|output| {
            format!(
                "{{\"contract_id\":\"{}\",\"media_type\":\"{}\",\"name\":\"{}\",\"path\":\"{}\"}}",
                output.contract_id(),
                output.media_type(),
                output.name(),
                output.path()
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    Ok(format!(concat!(
        "{{\"allow_substitution\":false,\"configuration\":{},\"contract_id\":\"kamerton:engine_protocol:1.0\",",
        "\"expected_outputs\":[{}],\"inputs\":[{{\"byte_count\":\"{}\",\"contract_id\":\"kamerton:engine_protocol:1.0\",",
        "\"media_type\":\"application/json\",\"name\":\"initialization_input\",\"path\":\"initialization-input.json\",\"sha256\":\"{}\"}}],",
        "\"output_directory\":\"outputs\",\"request_id\":\"ordinary-init\",\"requested_execution\":{{",
        "\"accumulation_dtype\":\"fp32\",\"backend_id\":\"cpu_scalar\",\"compute_dtype\":\"bf16\",",
        "\"configuration_id\":\"rust_educational_cpu_scalar_bf16\",\"device_id\":\"host_cpu\",",
        "\"engine_id\":\"rust_educational\",\"master_dtype\":\"fp32\",",
        "\"materialization_permission\":\"forbid\",\"provider_id\":\"project_owned_scalar\",",
        "\"storage_dtype\":\"bf16\",\"target_id\":\"cpu\"}},\"verb\":\"init\"}}"),
        configuration, declarations, input.len(), sha256_hex(input)).into_bytes())
}

fn process_arguments(directory: &Path) -> Vec<OsString> {
    vec![
        "init".into(),
        "--request".into(),
        directory.join("request.json").into_os_string(),
        "--report".into(),
        directory.join("outputs/report.json").into_os_string(),
    ]
}
