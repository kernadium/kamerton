//! Complete private graph observations from the ordinary one-use native forward/reverse owner.

use burn::tensor::{DType, TensorData, Transaction, bf16};
use kamerton_contracts::v1::{ElementDataType, ProtocolJsonValue};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};

use crate::engine::{backward, capture_parameters, forward_with_diagnostic_retention};

use super::selftest_case::{self, artifact};
use super::selftest_execution::SelftestExecutionError;
use super::selftest_fixture::{FixtureInventory, array, field, json, text};

#[cfg(test)]
#[path = "selftest_graph/when_retained_graph_is_executed_tests.rs"]
mod when_retained_graph_is_executed_tests;

pub(super) struct GraphObservation {
    pub(super) forward: Vec<u8>,
    pub(super) backward: Vec<u8>,
    pub(super) diagnostics: kamerton_diagnostics::DiagnosticInspection,
}

pub(super) fn admit_sources(inventory: &FixtureInventory) -> Result<(), String> {
    let manifest = manifest(inventory)?;
    selftest_case::configuration(inventory, &manifest)?;
    for role in [
        "initial_parameters",
        "phase01_expected_forward",
        "phase01_expected_backward",
    ] {
        let reference = artifact(&manifest, role)?;
        selftest_case::records(
            &inventory.golden_bytes(reference)?,
            text(field(reference, "sha256")?)?,
        )?;
    }
    for role in ["logical_input", "logical_target"] {
        selftest_case::binary32(&selftest_case::tensor(inventory, &manifest, role)?)?;
    }
    selftest_case::batch_identity(inventory, &manifest)?;
    Ok(())
}

pub(super) fn execute(
    inventory: &FixtureInventory,
) -> Result<GraphObservation, SelftestExecutionError> {
    let manifest = manifest(inventory)?;
    execute_case(inventory, &manifest)
}

fn execute_case(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
) -> Result<GraphObservation, SelftestExecutionError> {
    let configuration = selftest_case::configuration(inventory, manifest)?;
    let parameters = artifact(manifest, "initial_parameters")?;
    let bytes = inventory.golden_bytes(parameters)?;
    let (mut engine, _) = capture_parameters(
        &configuration,
        &bytes,
        text(field(parameters, "sha256")?)?,
        None,
    )
    .map_err(SelftestExecutionError::typed)?;
    let input = selftest_case::tensor(inventory, manifest, "logical_input")?;
    let target = selftest_case::tensor(inventory, manifest, "logical_target")?;
    let input_values = selftest_case::binary32(&input)?;
    let workload = configuration
        .workload_configuration()
        .ok_or("Burn graph workload absent")?;
    let loss = workload.loss_identity().ok_or("Burn graph loss absent")?;
    let target = super::graph::Target::from_record(
        loss,
        &target,
        u64::try_from(workload.batch_size()).map_err(SelftestExecutionError::typed)?,
        u64::try_from(configuration.model_configuration().output_width())
            .map_err(SelftestExecutionError::typed)?,
    )
    .map_err(|(code, message)| SelftestExecutionError::from_failure(code, message))?;
    // The same exact normalized original content identities as ordinary graph execution.
    let batch = selftest_case::batch_identity(inventory, manifest)?;
    let result =
        forward_with_diagnostic_retention(&mut engine, input.shape(), &input_values, &batch)
            .map_err(SelftestExecutionError::typed)?;
    let captured = crate::runner::diagnostic_snapshot::capture_private_forward(
        &configuration,
        &engine,
        &result,
    )
    .map_err(SelftestExecutionError::typed)?;
    let output_name = match loss {
        kamerton_configuration::LossIdentity::MeanSquaredError => "prediction",
        kamerton_configuration::LossIdentity::SoftmaxCrossEntropy => "logits",
    };
    let forward = capture_forward(&engine, &result, &batch, output_name)?;
    let reverse = backward(&mut engine, &result, &target.view(), &batch)
        .map_err(SelftestExecutionError::typed)?;
    let diagnostics = crate::runner::diagnostic_snapshot::capture_private_backward(
        &configuration,
        &engine,
        &result,
        &reverse,
        captured,
    )
    .map_err(SelftestExecutionError::typed)?;
    let output = super::backward::backward_output(&reverse)
        .map_err(|(code, message)| SelftestExecutionError::from_failure(code, message))?;
    let gradients = super::backward::gradients(reverse.gradient_registry())
        .map_err(|(code, message)| SelftestExecutionError::from_failure(code, message))?;
    let mut backward = selftest_case::records(&output, &sha256_hex(&output))?;
    backward.extend(selftest_case::records(&gradients, &sha256_hex(&gradients))?);
    let backward = encode_tensorpack(backward).map_err(SelftestExecutionError::typed)?;
    let observed = GraphObservation {
        forward,
        backward,
        diagnostics,
    };
    require_complete(inventory, manifest, &observed)?;
    if engine.diagnostic_tape().is_some() {
        return Err("Burn graph fixture reverse did not consume its one-use authority".into());
    }
    Ok(observed)
}

pub(super) fn manifest(inventory: &FixtureInventory) -> Result<ProtocolJsonValue, String> {
    let row = inventory.route_row("graph_case1a_forward_backward")?;
    let input = json(inventory.bytes(text(field(&row, "input_sha256")?)?)?)?;
    let sources = array(field(&input, "source_case_manifests")?)?;
    if sources.len() != 1
        || text(field(&input, "numeric_mode")?)? != inventory.execution.compute_dtype()
    {
        return Err("Burn graph fixture source closure or numeric mode differs".into());
    }
    json(inventory.reference_bytes(&sources[0])?)
}

fn capture_forward(
    engine: &crate::InitializedBurnEngine,
    result: &crate::BurnGraphForwardResult,
    batch: &str,
    output_name: &str,
) -> Result<Vec<u8>, SelftestExecutionError> {
    let (tape, cache) = engine
        .diagnostic_tape()
        .ok_or("Burn graph fixture forward stores absent")?;
    if cache.batch_identity() != batch
        || cache.parameter_generation_id() != engine.parameter_generation_id()
    {
        return Err("Burn graph fixture forward authority differs".into());
    }
    let mut transaction = Transaction::default();
    for block in &tape.blocks {
        transaction = transaction.register(block.residual_output.clone().without_autodiff());
    }
    let values = transaction
        .try_execute()
        .map_err(|error| format!("{error:?}"))?;
    if values.len() != tape.blocks.len() {
        return Err("Burn graph fixture residual observation closure differs".into());
    }
    let mut records = Vec::new();
    for (block_number, (block, data)) in tape.blocks.iter().zip(values).enumerate() {
        records.push(residual_record_for_dtype(
            &format!("blocks.{block_number:08}.next_residual_stream"),
            block.residual_output.dims(),
            data,
            if result.activation_data_type() == ElementDataType::BFloat16 {
                DType::BF16
            } else {
                DType::F32
            },
        )?);
    }
    records.push(
        TensorRecord::new(
            TensorName::parse(output_name).map_err(SelftestExecutionError::typed)?,
            result.activation_data_type(),
            result.output_shape().dimensions().to_vec(),
            super::graph::stored_payload(result.output_values(), result.activation_data_type()),
        )
        .map_err(SelftestExecutionError::typed)?,
    );
    encode_tensorpack(records).map_err(SelftestExecutionError::typed)
}

#[cfg(test)]
fn residual_record(
    name: &str,
    dimensions: [usize; 2],
    data: TensorData,
) -> Result<TensorRecord, SelftestExecutionError> {
    residual_record_for_dtype(name, dimensions, data, DType::BF16)
}

fn residual_record_for_dtype(
    name: &str,
    dimensions: [usize; 2],
    data: TensorData,
    dtype: DType,
) -> Result<TensorRecord, SelftestExecutionError> {
    if data.dtype() != dtype || data.shape().as_slice() != dimensions {
        return Err("Burn graph fixture residual dtype or shape differs".into());
    }
    let (element_type, payload) = match dtype {
        DType::BF16 => {
            let values = data
                .as_slice::<bf16>()
                .map_err(SelftestExecutionError::typed)?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(SelftestExecutionError::typed(
                    crate::BurnOptimizerComparisonExportError::NonFiniteDeviceTensor {
                        canonical_name: name.into(),
                    },
                ));
            }
            (
                ElementDataType::BFloat16,
                values
                    .iter()
                    .flat_map(|value| value.to_bits().to_le_bytes())
                    .collect(),
            )
        }
        DType::F32 => {
            let values = data
                .as_slice::<f32>()
                .map_err(SelftestExecutionError::typed)?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(SelftestExecutionError::typed(
                    crate::BurnOptimizerComparisonExportError::NonFiniteDeviceTensor {
                        canonical_name: name.into(),
                    },
                ));
            }
            (
                ElementDataType::Binary32,
                values
                    .iter()
                    .flat_map(|value| value.to_bits().to_le_bytes())
                    .collect(),
            )
        }
        _ => return Err("Burn graph fixture residual dtype is not offered".into()),
    };
    let shape = dimensions
        .iter()
        .map(|extent| u64::try_from(*extent).map_err(SelftestExecutionError::typed))
        .collect::<Result<Vec<_>, _>>()?;
    TensorRecord::new(
        TensorName::parse(name).map_err(SelftestExecutionError::typed)?,
        element_type,
        shape,
        payload,
    )
    .map_err(SelftestExecutionError::typed)
}

pub(super) fn require_complete(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    observed: &GraphObservation,
) -> Result<(), String> {
    require_diagnostic_gradients(&observed.diagnostics)?;
    for (role, bytes) in [
        ("phase01_expected_forward", &observed.forward),
        ("phase01_expected_backward", &observed.backward),
    ] {
        let expected = inventory.golden_bytes(artifact(manifest, role)?)?;
        selftest_case::require_inventory(&expected, bytes)?;
    }
    Ok(())
}

fn require_diagnostic_gradients(
    inspection: &kamerton_diagnostics::DiagnosticInspection,
) -> Result<(), String> {
    for field in [
        "per_neuron.activation_statistics",
        "per_neuron.gate_open_rate",
        "per_layer.activation_norm",
    ] {
        let values = inspection
            .metrics()
            .iter()
            .filter(|metric| metric.field().field_id().ends_with(field))
            .collect::<Vec<_>>();
        if values.is_empty()
            || values.iter().any(|metric| {
                metric.disposition()
                    != kamerton_diagnostics::DiagnosticEvidenceDisposition::Observed
            })
        {
            return Err("Burn private graph diagnostic forward stores are unavailable".into());
        }
    }
    let gradients = inspection
        .metrics()
        .iter()
        .filter(|metric| {
            metric
                .field()
                .field_id()
                .ends_with("per_weight_block.absolute_mean")
        })
        .collect::<Vec<_>>();
    if gradients.is_empty()
        || gradients.iter().any(|metric| {
            metric.disposition() != kamerton_diagnostics::DiagnosticEvidenceDisposition::Observed
        })
    {
        return Err("Burn private graph diagnostic gradients are unavailable".into());
    }
    if inspection.metrics().iter().any(|metric| {
        (metric
            .field()
            .field_id()
            .ends_with("per_neuron.gradient_statistics")
            || metric
                .field()
                .field_id()
                .ends_with("per_layer.gradient_norm"))
            && metric.disposition()
                != kamerton_diagnostics::DiagnosticEvidenceDisposition::NoEvidence
    }) {
        return Err("Burn private graph fabricated unsupported nonleaf diagnostic evidence".into());
    }
    Ok(())
}
