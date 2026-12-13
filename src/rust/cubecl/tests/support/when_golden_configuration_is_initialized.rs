//! The four canonical golden training configurations, consumed by the rust_cubecl executable.
//!
//! Generated configuration copies: canonical_golden_generator_v1, inputs spec/decisions and benchmarks/profiles.
//! Current `v1` suite, fp32 variant of each training
//! case. Each constant is the exact golden configuration artifact; its SHA-256 is asserted before
//! use. Init binds it to this engine by replacing only the execution section (rust_cubecl init joins the
//! configuration's execution section to the request) and setting the workload to null
//! (NAMESPACE-001 init requirement). Model and optimizer bytes stay exactly as the goldens write
//! them.

use std::error::Error;

use kamerton_cryptography::sha256_hex;

use crate::golden;

use super::process_fixture::{
    ProcessDirectory, REQUESTED_EXECUTION, input_reference, output_declaration, request_in,
    seed_input,
};

use kamerton_configuration::test_support::golden_configuration::{
    ADAMW32_CROSS_ENTROPY_CASE, ADAMW32_MSE_CASE, ADVERSARIAL_CASE, GoldenCase,
    HYBRID_CROSS_ENTROPY_CASE, bind_to_init,
};

struct GoldenRow {
    case_id: &'static str,
    golden: GoldenCase,
}

const GOLDEN_ROWS: [GoldenRow; 4] = [
    GoldenRow {
        case_id: "adversarial_cross_entropy_biasless",
        golden: ADVERSARIAL_CASE,
    },
    GoldenRow {
        case_id: "adamw32_mse_biasless",
        golden: ADAMW32_MSE_CASE,
    },
    GoldenRow {
        case_id: "adamw32_cross_entropy_output_bias",
        golden: ADAMW32_CROSS_ENTROPY_CASE,
    },
    GoldenRow {
        case_id: "hybrid_cross_entropy_output_bias",
        golden: HYBRID_CROSS_ENTROPY_CASE,
    },
];

#[test]
fn should_reproduce_golden_lineage_when_golden_training_configurations_initialize()
-> Result<(), Box<dyn Error>> {
    for row in &GOLDEN_ROWS {
        // Given: the exact golden configuration bound to this engine, its seed, and golden paths.
        let golden = &row.golden;
        assert_eq!(
            golden.configuration.as_bytes(),
            golden::artifact(golden.roster_id, "fp32", "configuration")?,
            "{}",
            row.case_id
        );
        let directory = ProcessDirectory::new()?;
        let request = init_request(golden, &directory)?;

        // When: the black-box executable runs init exactly as the protocol harness does.
        let output = directory.run_reporting("init", &request, "objects/report.json")?;

        // Then: the configuration is admitted and the golden initialization lineage results.
        assert_golden_lineage(golden, &directory, output.status.code())?;
    }
    Ok(())
}

fn assert_golden_lineage(
    golden: &GoldenCase,
    directory: &ProcessDirectory,
    exit_code: Option<i32>,
) -> Result<(), Box<dyn Error>> {
    let report = directory.read("objects/report.json").unwrap_or_default();
    assert_eq!(exit_code, Some(0), "{}", String::from_utf8_lossy(&report));
    let record = String::from_utf8(directory.read("objects/record.json")?)?;
    let configuration = kamerton_configuration::AdmittedConfiguration::admit(
        golden.configuration.as_bytes(),
        golden.configuration.len() as u64,
        &sha256_hex(golden.configuration.as_bytes()),
    )?;
    let model_identity = kamerton_configuration::model_sha256(configuration.model_configuration())?;
    assert!(record.contains(&format!("\"model_sha256\":\"{model_identity}\"")));
    let expected_state = golden::artifact(
        golden.roster_id,
        "fp32",
        "initial_optimizer_state_tensorpack",
    )?;
    assert_eq!(
        directory.read(&golden_path(&expected_state))?,
        expected_state
    );
    if golden.seeded_parameters {
        let expected_parameters = golden::artifact(golden.roster_id, "fp32", "initial_parameters")?;
        assert_eq!(
            directory.read(&golden_path(&expected_parameters))?,
            expected_parameters
        );
        assert_eq!(
            record.as_bytes(),
            golden::artifact(golden.roster_id, "fp32", "initialization_record")?
        );
        assert_eq!(
            directory.read("objects/ledger.json")?,
            golden::artifact(golden.roster_id, "fp32", "initial_neuron_reset_ledger")?
        );
    }
    Ok(())
}

fn init_request(
    golden: &GoldenCase,
    directory: &ProcessDirectory,
) -> Result<String, Box<dyn Error>> {
    let seed = seed_input(0x123);
    directory.write("seed.json", &seed)?;
    let parameters = golden_path(&golden::artifact(
        golden.roster_id,
        "fp32",
        "initial_parameters",
    )?);
    let state = golden_path(&golden::artifact(
        golden.roster_id,
        "fp32",
        "initial_optimizer_state_tensorpack",
    )?);
    directory.create_directory(parameters.rsplit_once('/').ok_or("parameters parent")?.0)?;
    directory.create_directory(state.rsplit_once('/').ok_or("state parent")?.0)?;
    let tensorpack = (
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    );
    let optimizer_state = ("kamerton:optimizer_state:1.0", "application/json");
    let outputs = [
        output_declaration(
            "initial_parameters",
            tensorpack.0,
            tensorpack.1,
            &parameters,
        ),
        output_declaration(
            "initialization_record",
            "kamerton:initialization:1.0",
            "application/json",
            "objects/record.json",
        ),
        output_declaration(
            "initial_optimizer_state_tensorpack",
            tensorpack.0,
            tensorpack.1,
            &state,
        ),
        output_declaration(
            "initial_neuron_reset_ledger",
            optimizer_state.0,
            optimizer_state.1,
            "objects/ledger.json",
        ),
        output_declaration(
            "initial_optimizer_state",
            optimizer_state.0,
            optimizer_state.1,
            "objects/descriptor.json",
        ),
    ]
    .join(",");
    Ok(request_in(
        "init",
        &bind_to_init(golden.configuration, REQUESTED_EXECUTION)?,
        &input_reference("initialization_input", "seed.json", &seed),
        &outputs,
        "objects",
    ))
}

fn golden_path(bytes: &[u8]) -> String {
    let digest = sha256_hex(bytes);
    format!("objects/sha256/{}/{digest}", &digest[..2])
}
