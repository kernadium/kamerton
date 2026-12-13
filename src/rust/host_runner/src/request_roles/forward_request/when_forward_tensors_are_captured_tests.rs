//! Large-batch forward input/target capture bounded by the admitted model and batch.

use super::capture_policy;
use super::forward_tensor_extent::single_record_extent;
use super::when_forward_parameters_are_captured::{directory, forward_values, network_one};
use kamerton_configuration::{LossIdentity, WorkloadConfiguration};
use kamerton_contracts::v1::{ArtifactReference, ElementDataType, EngineRequest};
use kamerton_runner_support::{
    authenticate_inputs, authenticate_inputs_with_policy, authenticate_memory_inputs,
    authenticate_memory_inputs_with_policy,
};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::{error::Error, fs};

const ORIGINAL_CAPTURE_LIMIT: u64 = 16 * 1024 * 1024;
// derived: the smallest power-of-two batch whose network 1 input (width 32, binary32) exceeds
// the original 16 MiB capture bound; the batch-size trial grows to at least this extent.
const LARGE_BATCH: u64 = 131_072;
const PARAMETERS: &[u8] = b"p";
const CONTROL: &[u8] = br#"{"forward_count":1,"schema":"kamerton.forward-sequence-control/v1"}"#;

fn tensorpack(name: &str, dimensions: Vec<u64>, element: ElementDataType) -> Vec<u8> {
    let element_count: u64 = dimensions.iter().product();
    let payload = vec![0; usize::try_from(element_count * element.byte_count()).unwrap_or(0)];
    TensorName::parse(name)
        .and_then(|name| TensorRecord::new(name, element, dimensions, payload))
        .and_then(|record| encode_tensorpack(vec![record]))
        .unwrap_or_default()
}

fn large_input() -> Vec<u8> {
    tensorpack("input", vec![LARGE_BATCH, 32], ElementDataType::Binary32)
}

fn workload(loss: Option<LossIdentity>) -> Result<WorkloadConfiguration, Box<dyn Error>> {
    Ok(WorkloadConfiguration::new(
        i32::try_from(LARGE_BATCH)?,
        loss,
    )?)
}

fn evaluation_request(input: &[u8], target: &[u8]) -> Result<EngineRequest, Box<dyn Error>> {
    Ok(EngineRequest::new(forward_values(
        network_one()?,
        workload(Some(LossIdentity::MeanSquaredError))?,
        &[
            ("parameters", PARAMETERS),
            ("input", input),
            ("target", target),
        ],
        &["output", "loss"],
    )?))
}

/// Returns whether both the file and memory routes refuse to capture every declared role.
fn both_routes_refuse(
    request: &EngineRequest,
    supplied: &[(&str, &[u8])],
) -> Result<bool, Box<dyn Error>> {
    let Ok(policy) = capture_policy(request) else {
        return Ok(true);
    };
    let roles: Vec<&str> = supplied.iter().map(|(name, _)| *name).collect();
    let root = directory()?;
    for (name, bytes) in supplied {
        fs::write(root.join(name), bytes)?;
    }
    let file =
        authenticate_inputs_with_policy(&root.join("request.json"), request, &roles, &policy);
    let memory = authenticate_memory_inputs_with_policy(request, supplied, &roles, &policy);
    fs::remove_dir_all(root)?;
    Ok(file.is_err() && memory.is_err())
}

fn extent(name: &str, dimensions: &[u64]) -> Result<usize, Box<dyn Error>> {
    let extent = single_record_extent(name, dimensions, ElementDataType::Binary32)
        .map_err(|_| "valid layout extent refused")?;
    Ok(usize::try_from(extent)?)
}

#[rstest::rstest]
#[case::input_matrix("input", vec![3, 5], ElementDataType::Binary32)]
#[case::regression_target("target", vec![3, 1], ElementDataType::Binary32)]
#[case::class_target("target", vec![7], ElementDataType::Unsigned32)]
#[case::exact_alignment("header_ends_exactly_on_the_sixty_four_byte_bound", vec![2, 2], ElementDataType::Binary32)]
fn should_equal_the_encoded_size_when_a_single_record_extent_is_derived(
    #[case] name: &str,
    #[case] dimensions: Vec<u64>,
    #[case] element: ElementDataType,
) -> Result<(), Box<dyn Error>> {
    // Given: a real one-record TensorPack written by the shared canonical writer.
    let encoded = tensorpack(name, dimensions.clone(), element);
    assert!(!encoded.is_empty());
    // When: the bound is derived from its name, shape and element type alone.
    let extent = single_record_extent(name, &dimensions, element)
        .map_err(|_| "valid layout extent refused")?;
    // Then: the bound is the exact file size, neither looser nor tighter.
    assert_eq!(extent, encoded.len() as u64);
    Ok(())
}

#[test]
fn should_capture_a_large_batch_input_and_target_when_they_fit_their_shape_extents()
-> Result<(), Box<dyn Error>> {
    // Given: a network 1 evaluation forward at batch 131072 with an input just over 16 MiB.
    let input = large_input();
    let target = tensorpack("target", vec![LARGE_BATCH, 1], ElementDataType::Binary32);
    assert!(input.len() as u64 > ORIGINAL_CAPTURE_LIMIT);
    assert_eq!(
        single_record_extent("input", &[LARGE_BATCH, 32], ElementDataType::Binary32).ok(),
        Some(input.len() as u64)
    );
    let request = evaluation_request(&input, &target)?;
    let supplied: [(&str, &[u8]); 3] = [
        ("parameters", PARAMETERS),
        ("input", input.as_slice()),
        ("target", target.as_slice()),
    ];
    let roles = ["parameters", "input", "target"];
    let root = directory()?;
    for (name, bytes) in supplied {
        fs::write(root.join(name), bytes)?;
    }
    // When: the admitted shape policy captures through both ingress routes.
    let policy = capture_policy(&request).map_err(|_| "valid shape policy refused")?;
    let file =
        authenticate_inputs_with_policy(&root.join("request.json"), &request, &roles, &policy)
            .map_err(|_| "valid file input refused")?;
    let memory = authenticate_memory_inputs_with_policy(&request, &supplied, &roles, &policy)
        .map_err(|_| "valid memory input refused")?;
    // Then: both hold the exact bytes, while the default law still refuses the large input.
    for captured in [&file, &memory] {
        assert_eq!(captured.bytes("input"), Some(input.as_slice()));
        assert_eq!(captured.bytes("target"), Some(target.as_slice()));
    }
    assert!(authenticate_inputs(&root.join("request.json"), &request, &roles).is_err());
    assert!(authenticate_memory_inputs(&request, &supplied, &roles).is_err());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn should_capture_a_large_sequence_step_input_when_it_fits_the_input_extent()
-> Result<(), Box<dyn Error>> {
    // Given: a weights-only resident forward sequence whose one step input exceeds 16 MiB.
    let input = large_input();
    let supplied: [(&str, &[u8]); 3] = [
        ("parameters", PARAMETERS),
        ("forward_sequence_control", CONTROL),
        ("step_00000000_input", input.as_slice()),
    ];
    let request = EngineRequest::new(forward_values(
        network_one()?,
        workload(None)?,
        &supplied,
        &["output"],
    )?);
    // When: the sequence policy captures the step role from memory.
    let policy = capture_policy(&request).map_err(|_| "valid sequence policy refused")?;
    let captured = authenticate_memory_inputs_with_policy(
        &request,
        &supplied,
        &["parameters", "step_00000000_input"],
        &policy,
    )
    .map_err(|_| "valid step input refused")?;
    // Then: the step role receives the same input-shape allowance as an ordinary input.
    assert_eq!(
        captured.bytes("step_00000000_input"),
        Some(input.as_slice())
    );
    Ok(())
}

#[rstest::rstest]
#[case::input_beyond_shape("input")]
#[case::target_beyond_shape_and_old_bound("target")]
#[case::tampered_byte("tampered")]
#[case::large_json_control("json")]
#[case::training_verb("train")]
fn should_refuse_large_batch_capture_when_a_declaration_or_byte_exceeds_its_law(
    #[case] fault: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: synthetic transport bytes around the batch-131072 shape extents.
    let input_extent = extent("input", &[LARGE_BATCH, 32])?;
    let target_extent = extent("target", &[LARGE_BATCH, 1])?;
    let input = vec![0; input_extent + usize::from(fault == "input")];
    // A target below 16 MiB keeps the original law and its downstream decoder refusal, so the
    // over-shape target here also exceeds the original bound.
    let target = if fault == "target" {
        vec![0; usize::try_from(ORIGINAL_CAPTURE_LIMIT)? + 1]
    } else {
        vec![0; target_extent]
    };
    let mut tampered = input.clone();
    tampered[input_extent / 2] ^= 1;
    let large_control = vec![b' '; input_extent];
    let declared: Vec<(&str, &[u8])> = vec![
        ("parameters", PARAMETERS),
        ("input", input.as_slice()),
        ("target", target.as_slice()),
    ];
    let mut values = forward_values(
        network_one()?,
        workload(Some(LossIdentity::MeanSquaredError))?,
        &declared,
        &["output", "loss"],
    )?;
    let mut supplied = declared.clone();
    if fault == "tampered" {
        supplied[1] = ("input", tampered.as_slice());
    } else if fault == "json" {
        let mut inputs = values.inputs.into_vec();
        inputs.push(super::when_forward_parameters_are_captured::reference(
            "parameter_state_report",
            &large_control,
        ));
        values.inputs = inputs.into_boxed_slice();
        supplied.push(("parameter_state_report", large_control.as_slice()));
    } else if fault == "train" {
        values.verb = "train".into();
    }
    // When: the policy is derived and, if admitted, both ingress routes capture every role.
    let refused = both_routes_refuse(&EngineRequest::new(values), &supplied)?;
    // Then: no shape overrun, changed byte, oversized JSON control or training input is admitted.
    assert!(refused, "{fault}");
    Ok(())
}

fn training_inputs(param_bytes: u64, state_bytes: u64) -> Box<[ArtifactReference]> {
    let tensor = |name: &str, count: u64| {
        ArtifactReference::new(
            name.into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            format!("{name}.tp").into(),
            count.to_string().into(),
            "0".repeat(64).into(),
        )
    };
    let json = |name: &str| {
        let contract = match name {
            "initialization_record" => kamerton_configuration::INITIALIZATION_CONTRACT_ID,
            "freeze_selection" => kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID,
            _ => "kamerton:optimizer_state:1.0",
        };
        ArtifactReference::new(
            name.into(),
            contract.into(),
            "application/json".into(),
            format!("{name}.json").into(),
            "100".into(),
            "0".repeat(64).into(),
        )
    };
    vec![
        tensor("parameters", param_bytes),
        json("optimizer_state"),
        tensor("optimizer_state_tensorpack", state_bytes),
        json("neuron_reset_ledger"),
        json("initialization_record"),
        tensor("input", 128),
        tensor("target", 128),
        json("freeze_selection"),
    ]
    .into_boxed_slice()
}

fn training_outputs() -> Box<[kamerton_contracts::v1::OutputDeclaration]> {
    let output_tp = |name: &str| {
        kamerton_contracts::v1::OutputDeclaration::new(
            name.into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            format!("outputs/{name}").into(),
        )
    };
    let output_json = |name: &str| {
        kamerton_contracts::v1::OutputDeclaration::new(
            name.into(),
            "kamerton:optimizer_state:1.0".into(),
            "application/json".into(),
            format!("outputs/{name}.json").into(),
        )
    };
    vec![
        output_tp("output"),
        output_tp("backward_output"),
        output_tp("gradient_snapshot"),
        output_tp("next_parameters"),
        output_json("next_optimizer_state"),
        output_tp("next_optimizer_state_tensorpack"),
        output_json("next_neuron_reset_ledger"),
    ]
    .into_boxed_slice()
}

fn large_training_request(
    model: kamerton_configuration::ModelConfiguration,
    param_bytes: u64,
    state_bytes: u64,
) -> Result<EngineRequest, Box<dyn Error>> {
    let source = kamerton_configuration::test_support::GRAPH_ONLY;
    let admitted = kamerton_configuration::AdmittedConfiguration::admit(
        source,
        source.len() as u64,
        &kamerton_cryptography::sha256_hex(source),
    )?;
    let execution = admitted.execution_configuration().clone();
    let optimizer = kamerton_configuration::OptimizerConfiguration::new(
        kamerton_configuration::OptimizerVariant::AdamW32,
        0.01,
        0.9,
        0.999,
        1.0e-8,
        0.1,
    )?;
    let workload = WorkloadConfiguration::new(1, Some(LossIdentity::MeanSquaredError))?;
    let configuration = kamerton_configuration::ConfigurationRecord::new(
        model,
        Some(optimizer),
        execution.clone(),
        Some(workload),
    );
    Ok(EngineRequest::new(
        kamerton_contracts::v1::EngineRequestValues {
            contract_id: kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID.into(),
            request_id: "large_training".into(),
            verb: "train-step".into(),
            output_directory: "outputs".into(),
            requested_execution: execution.to_protocol_execution(),
            allow_substitution: false,
            configuration: kamerton_contracts::v1::parse_json(
                &kamerton_configuration::serialize_configuration(&configuration)?,
            )?,
            inputs: training_inputs(param_bytes, state_bytes),
            expected_outputs: training_outputs(),
        },
    ))
}

#[test]
fn should_admit_shape_bounded_parameters_and_optimizer_state_when_training_exceeds_sixteen_mib()
-> Result<(), Box<dyn Error>> {
    // Given: a valid train-step request for Network 1 where parameters and optimizer state exceed 16 MiB.
    let model = network_one()?;
    let plan = kamerton_configuration::ParameterShapePlan::new(&model);
    let param_budget = kamerton_host_parameters::parameter_resource_budget(&plan)?;
    let state_budget = kamerton_host_optimizer::state_resource_budget(
        &plan,
        kamerton_configuration::OptimizerVariant::AdamW32,
    )?;
    assert!(param_budget.maximum_file_byte_count() > ORIGINAL_CAPTURE_LIMIT);
    assert!(state_budget.maximum_file_byte_count() > ORIGINAL_CAPTURE_LIMIT);
    let request = large_training_request(
        model,
        param_budget.maximum_file_byte_count(),
        state_budget.maximum_file_byte_count(),
    )?;

    // When: the runner derives the input capture policy for train-step.
    let policy = capture_policy(&request).map_err(|_| "train-step capture policy refused")?;

    // Then: parameters and optimizer state are granted their shape-derived allowances > 16 MiB.
    assert_eq!(
        policy.maximum(&request.inputs()[0]),
        param_budget.maximum_file_byte_count()
    );
    assert_eq!(
        policy.maximum(&request.inputs()[2]),
        state_budget.maximum_file_byte_count()
    );
    assert_eq!(policy.maximum(&request.inputs()[1]), ORIGINAL_CAPTURE_LIMIT);
    Ok(())
}
