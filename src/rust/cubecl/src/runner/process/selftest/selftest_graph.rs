//! Report-neutral full graph fixture execution through the ordinary native composition.
use kamerton_configuration::{AdmittedConfiguration, LossIdentity};
use kamerton_contracts::v1::{ElementDataType, ExecutionConfiguration, ProtocolJsonValue};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::TensorRecord;

use crate::{
    CubeClGraphTarget, backward, capture_parameters, evaluate_loss, export_activation_cache,
    forward,
};

use super::graph_tensors;
use super::operation_failure::OperationFailure;
use super::selftest_case::{self, artifact};
use super::selftest_fixture::{FixtureInventory, array, field, json, text};

#[cfg(test)]
#[path = "selftest_graph/when_graph_fixture_is_executed_tests.rs"]
mod when_graph_fixture_is_executed_tests;
#[cfg(all(test, feature = "hip"))]
#[path = "selftest_graph/when_graph_reference_is_judged_tests.rs"]
mod when_graph_reference_is_judged_tests;

pub(super) struct GraphExecution {
    pub(super) forward: Vec<TensorRecord>,
    pub(super) backward: Vec<TensorRecord>,
}

pub(super) fn execute(
    device: &cubecl::Device,
    inventory: &FixtureInventory,
    input: &ProtocolJsonValue,
    execution: &ExecutionConfiguration,
) -> Result<GraphExecution, OperationFailure> {
    let manifests = array(field(input, "source_case_manifests")?)?;
    if manifests.len() != 1 || text(field(input, "numeric_mode")?)? != execution.compute_dtype() {
        return Err(OperationFailure::io(
            "graph fixture source/route binding differs",
        ));
    }
    let manifest = json(inventory.reference_bytes(&manifests[0])?)?;
    let configuration = selftest_case::configuration(inventory, &manifest, execution)?;
    run(device, inventory, &manifest, &configuration)
}

fn run(
    device: &cubecl::Device,
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    configuration: &AdmittedConfiguration,
) -> Result<GraphExecution, OperationFailure> {
    let reference = artifact(manifest, "initial_parameters")?;
    let parameters = inventory.golden_bytes(reference)?;
    let mut engine = capture_parameters(
        device,
        configuration,
        &parameters,
        u64::try_from(parameters.len()).map_err(OperationFailure::io)?,
        text(field(reference, "sha256")?)?,
    )?;
    let input = selftest_case::tensor(inventory, manifest, "logical_input")?;
    let target = selftest_case::tensor(inventory, manifest, "logical_target")?;
    let input_values = selftest_case::binary32(&input)?;
    let workload = *configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::io("graph fixture workload is absent"))?;
    let (target_values, class_index) = target_values(&target, workload.loss_identity())?;
    let target = if target.data_type() == ElementDataType::Binary32 {
        CubeClGraphTarget::MeanSquaredError {
            shape: target.shape(),
            values: &target_values,
        }
    } else {
        CubeClGraphTarget::SoftmaxCrossEntropy {
            shape: target.shape(),
            class_index: &class_index,
        }
    };
    let batch = sha256_hex(&inventory.golden_bytes(artifact(manifest, "logical_input")?)?);
    let result = forward(&mut engine, workload, input.shape(), &input_values, &batch)?;
    let loss = evaluate_loss(&engine, &result, &target, &batch)?;
    let cache = export_activation_cache(&engine, &result, configuration.configuration_sha256())
        .map_err(OperationFailure::failed)?;
    let forward = forward_records(configuration, manifest, inventory, &result, cache, loss)?;
    let reverse = backward(&mut engine, &result, &target, &batch)?;
    let mut backward = graph_tensors::gradient_records(reverse.gradient_registry())?;
    backward.push(graph_tensors::activation_record(
        "input_gradient",
        reverse.input_gradient_shape(),
        reverse.input_gradient_values(),
        graph_tensors::stores_bfloat16(configuration),
    )?);
    backward.push(graph_tensors::loss_record(reverse.loss())?);
    Ok(GraphExecution { forward, backward })
}

fn target_values(
    record: &TensorRecord,
    loss: Option<LossIdentity>,
) -> Result<(Vec<f32>, Vec<u32>), OperationFailure> {
    match (loss, record.data_type()) {
        (Some(LossIdentity::MeanSquaredError), ElementDataType::Binary32) => {
            Ok((selftest_case::binary32(record)?, Vec::new()))
        }
        (Some(LossIdentity::SoftmaxCrossEntropy), ElementDataType::Unsigned32) => {
            // Contract: TensorPack unsigned32 class labels use exact little-endian 4-byte words.
            let labels = record
                .payload()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| u32::from_le_bytes(*bytes))
                .collect();
            Ok((Vec::new(), labels))
        }
        _ => Err(OperationFailure::io(
            "retained target dtype/loss binding differs",
        )),
    }
}

fn forward_records(
    configuration: &AdmittedConfiguration,
    manifest: &ProtocolJsonValue,
    inventory: &FixtureInventory,
    result: &crate::CubeClGraphForwardResult,
    cache: Vec<TensorRecord>,
    loss: f32,
) -> Result<Vec<TensorRecord>, OperationFailure> {
    let reference = artifact(manifest, "phase01_expected_forward")?;
    let expected = inventory.golden_bytes(reference)?;
    let expected = selftest_case::records(&expected, text(field(reference, "sha256")?)?)?;
    expected
        .iter()
        .map(|record| match record.name().as_str() {
            name @ ("prediction" | "logits") => graph_tensors::activation_record(
                name,
                result.output_shape(),
                result.output_values(),
                graph_tensors::stores_bfloat16(configuration),
            ),
            "loss" => graph_tensors::loss_record(loss),
            name => cache
                .iter()
                .find(|observed| observed.name().as_str() == name)
                .cloned()
                .ok_or_else(|| {
                    OperationFailure::failed(
                        "ordinary retained graph omitted a required forward observable",
                    )
                }),
        })
        .collect()
}
