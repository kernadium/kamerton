//! Black-box Given/When/Then coverage for the HIP-only rust_cubecl executable, with independent
//! test-only host kernel references for its publication bytes.

#![cfg(all(not(target_family = "wasm"), feature = "hip"))]

#[path = "../../test_support/golden.rs"]
mod golden;

#[path = "support/graph/when_backward_is_exercised.rs"]
mod backward_cases;
#[path = "support/graph/when_bfloat16_graph_is_exercised.rs"]
mod bfloat16_graph_cases;
#[path = "support/cache/cache_chain.rs"]
mod cache_chain;
#[path = "support/cache/when_cache_lineage_is_continued.rs"]
mod cache_lineage_cases;
#[path = "support/cache/when_cache_is_republished.rs"]
mod cache_republication_cases;
#[path = "support/cache/when_backward_runs_from_cache.rs"]
mod cached_backward_cases;
#[path = "support/when_capabilities_are_queried.rs"]
mod capability_cases;
#[path = "support/capture_fixture.rs"]
mod capture_fixture;
#[path = "support/graph/when_forward_is_exercised.rs"]
mod forward_cases;
#[path = "support/when_golden_configuration_is_initialized.rs"]
mod golden_configuration_cases;
#[path = "support/graph/graph.rs"]
mod graph_fixture;
#[cfg(feature = "hip")]
#[path = "support/graph/when_hip_route_is_exercised.rs"]
mod hip_route_cases;
#[path = "support/when_initial_state_authority_is_checked.rs"]
mod initial_state_cases;
#[path = "support/when_inspection_capture_is_exercised.rs"]
mod inspection_capture_cases;
#[path = "support/when_inspection_is_exercised.rs"]
mod inspection_cases;
#[path = "support/training/when_neurons_are_reset.rs"]
mod neuron_reset_cases;
#[path = "support/training/when_optimizer_update_is_applied.rs"]
mod optimizer_update_cases;
#[path = "support/when_ordinary_lineage_is_continued.rs"]
mod ordinary_lineage_cases;
#[path = "support/when_parameter_state_is_adopted.rs"]
mod parameter_state_cases;
#[path = "support/process.rs"]
mod process_fixture;
#[path = "support/when_process_is_refused.rs"]
mod refusal_cases;
#[path = "support/training/reset_chain.rs"]
mod reset_chain;
#[path = "support/training/when_reset_state_is_consumed.rs"]
mod reset_consumer_cases;
#[path = "support/training/when_reset_lineage_is_joined.rs"]
mod reset_lineage_cases;
#[path = "support/resident/when_resident_forward_is_published.rs"]
mod resident_forward_cases;
#[path = "support/when_runner_serialization_is_exercised.rs"]
mod serialization_cases;
#[path = "support/training/when_train_is_exercised.rs"]
mod train_cases;
#[path = "support/training/train_sequence_chain.rs"]
mod train_sequence_chain;
#[path = "support/training/when_train_step_is_exercised.rs"]
mod train_step_cases;
#[path = "support/training/train_step_chain.rs"]
mod train_step_chain;
#[path = "support/training/training_chain.rs"]
mod training_chain;

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::AuthenticatedInitializationInput;
use kamerton_cryptography::sha256_hex;
use kamerton_cubecl::CubeClOptimizerAllocationPort;
use kamerton_cubecl::optimizer::OptimizerStateLoadArtifacts;
use process_fixture::{
    ProcessDirectory, admitted, configuration, graph_only_configuration, init_outputs,
    init_request, input_reference, parameter_fingerprint, request, seed_input, string_member,
};

const PARAMETER_ROLES: [&str; 2] = ["initial_parameters", "initialization_record"];
const TRAINING_OPTIMIZER: &str = r#"{"beta_one":0.8999999761581421,"beta_two":0.9990000128746033,"learning_rate":0.009999999776482582,"optimizer_epsilon":9.99999993922529e-9,"optimizer_variant":"adamw32","variant_payload":{},"weight_decay":0.10000000149011612}"#;

#[test]
fn should_publish_parameters_and_record_when_graph_only_init_executes() -> Result<(), Box<dyn Error>>
{
    // Given: one exact graph-only init request and empty create-once destinations.
    let directory = ProcessDirectory::new()?;
    let configuration = graph_only_configuration();
    let init = init_request(&directory, &configuration, &PARAMETER_ROLES)?;

    // When: the executable runs init on the HIP route.
    let output = directory.run("init", &init)?;

    // Then: both outputs, the report and the lineage record agree on one initial generation.
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stdout.is_empty() && output.stderr.is_empty());
    let parameters = directory.read("outputs/initial_parameters.bin")?;
    let record = String::from_utf8(directory.read("outputs/initialization_record.bin")?)?;
    let report = directory.report()?;
    assert!(report.contains("\"status\":\"success\""));
    assert!(report.contains(&sha256_hex(&parameters)));
    assert!(report.contains(&sha256_hex(record.as_bytes())));
    assert!(report.contains("\"snapshots\":[]"));
    assert_eq!(
        string_member(&record, "parameter_generation_id"),
        Some(parameter_fingerprint(
            &parameters,
            &admitted(&configuration)?
        )?)
    );
    assert!(record.contains(&sha256_hex(&parameters)));
    assert!(record.contains("\"initial_state_tensorpack_or_null\":null"));
    Ok(())
}

#[test]
fn should_publish_native_owner_bytes_when_process_initializes() -> Result<(), Box<dyn Error>> {
    // Given: the same configuration and seed admitted through the native library API.
    let directory = ProcessDirectory::new()?;
    let configuration = graph_only_configuration();
    let init = init_request(&directory, &configuration, &PARAMETER_ROLES)?;
    let seed = seed_input(0x123);
    let native_input = AuthenticatedInitializationInput::admit(
        &seed,
        u64::try_from(seed.len())?,
        &sha256_hex(&seed),
    )?;
    let native = kamerton_cubecl::initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &admitted(&configuration)?,
        &native_input,
    )?;

    // When: the black-box process initializes from the authenticated request.
    let output = directory.run("init", &init)?;

    // Then: the process publishes exactly the native owner's checkpoint bytes.
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        directory.read("outputs/initial_parameters.bin")?,
        kamerton_cubecl::dump_state(&native)?.bytes()
    );
    Ok(())
}

#[test]
fn should_publish_identical_bytes_when_the_same_init_request_runs_twice()
-> Result<(), Box<dyn Error>> {
    // Given: two independent directories holding the same init request.
    let first = ProcessDirectory::new()?;
    let second = ProcessDirectory::new()?;
    let configuration = graph_only_configuration();
    let first_request = init_request(&first, &configuration, &PARAMETER_ROLES)?;
    let second_request = init_request(&second, &configuration, &PARAMETER_ROLES)?;

    // When: two separate processes execute it.
    let first_output = first.run("init", &first_request)?;
    let second_output = second.run("init", &second_request)?;

    // Then: every published byte, including the report, is identical.
    assert_eq!(first_output.status.code(), Some(0));
    assert_eq!(second_output.status.code(), Some(0));
    for relative in [
        "outputs/initial_parameters.bin",
        "outputs/initialization_record.bin",
        "outputs/report.json",
    ] {
        assert_eq!(first.read(relative)?, second.read(relative)?, "{relative}");
    }
    Ok(())
}

#[test]
fn should_publish_outputs_in_declaration_order_when_roles_are_reversed()
-> Result<(), Box<dyn Error>> {
    // Given: an init request declaring the record before the parameters.
    let directory = ProcessDirectory::new()?;
    let reversed = ["initialization_record", "initial_parameters"];
    let init = init_request(&directory, &graph_only_configuration(), &reversed)?;

    // When: the executable publishes the declared set.
    let output = directory.run("init", &init)?;

    // Then: the set commits and the report lists the outputs in the declared order.
    assert_eq!(output.status.code(), Some(0));
    let report = directory.report()?;
    let record = report
        .find("\"name\":\"initialization_record\"")
        .ok_or("record")?;
    let parameters = report
        .find("\"name\":\"initial_parameters\"")
        .ok_or("parameters")?;
    assert!(record < parameters);
    Ok(())
}

fn training_init(
    directory: &ProcessDirectory,
    variant: &str,
) -> Result<(String, String, Vec<u8>), Box<dyn Error>> {
    let optimizer = TRAINING_OPTIMIZER.replace(
        "\"optimizer_variant\":\"adamw32\"",
        &format!("\"optimizer_variant\":\"{variant}\""),
    );
    let training = configuration(&optimizer, "null");
    let seed = seed_input(0x123);
    directory.write("seed.json", &seed)?;
    let outputs = init_outputs(&PARAMETER_ROLES) + "," + &training_state_outputs();
    let init = request(
        "init",
        &training,
        &input_reference("initialization_input", "seed.json", &seed),
        &outputs,
    );
    Ok((training, init, seed))
}

#[test]
fn should_publish_loadable_fresh_training_lineage_when_init_executes_each_optimizer_variant()
-> Result<(), Box<dyn Error>> {
    for variant in ["adamw32", "hybrid_blockwise_adamw8bit"] {
        // Given: a complete training configuration for one optimizer variant and its seed.
        let directory = ProcessDirectory::new()?;
        let (training, init, seed) = training_init(&directory, variant)?;

        // When: the executable initializes parameters and fresh optimizer lineage.
        let output = directory.run("init", &init)?;

        // Then: the record, ledger root, and descriptor bind one lineage the native loader admits.
        assert_eq!(output.status.code(), Some(0), "{variant}");
        let record = directory.read("outputs/initialization_record.bin")?;
        let state = directory.read("outputs/initial_optimizer_state_tensorpack.bin")?;
        let ledger = directory.read("outputs/initial_neuron_reset_ledger.bin")?;
        let descriptor = directory.read("outputs/initial_optimizer_state.bin")?;
        assert!(String::from_utf8(record.clone())?.contains(&sha256_hex(&state)));
        let root = format!(
            "{{\"initialization_event_identity_sha256\":\"{}\",\
             \"neuron_reset_generation_entries\":[],\
             \"schema\":\"kamerton.neuron-reset-generation-ledger/v1\"}}",
            sha256_hex(&record)
        );
        assert_eq!(ledger, root.as_bytes(), "{variant}");
        let admitted_training = admitted(&training)?;
        let engine = kamerton_cubecl::initialize(
            &cubecl::Device::Cpu(CpuDevice),
            &admitted_training,
            &AuthenticatedInitializationInput::admit(
                &seed,
                u64::try_from(seed.len())?,
                &sha256_hex(&seed),
            )?,
        )?;
        let loaded = kamerton_cubecl::optimizer::load_state(
            &admitted_training,
            engine.parameter_registry(),
            OptimizerStateLoadArtifacts::new(
                &descriptor,
                &state,
                &ledger,
                u64::try_from(descriptor.len())?,
                &sha256_hex(&descriptor),
            ),
            &CubeClOptimizerAllocationPort::new(&engine),
        )?;
        assert!(
            loaded.neuron_reset_ledger().entries().is_empty(),
            "{variant}"
        );
    }
    Ok(())
}

fn training_state_outputs() -> String {
    [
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
    ]
    .iter()
    .map(|(role, contract, media)| {
        format!(
            r#"{{"contract_id":"{contract}","media_type":"{media}","name":"{role}","path":"outputs/{role}.bin"}}"#
        )
    })
    .collect::<Vec<_>>()
    .join(",")
}
