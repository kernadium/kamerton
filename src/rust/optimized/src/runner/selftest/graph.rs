//! Retained graph observations through rust_optimized's actual distinct native kernels and one-use backward.

use crate::engine::{Parameters, Target};
use kamerton_contracts::v1::{ExecutionConfiguration, ProtocolJsonValue};
use kamerton_host_runner::selftest::{
    artifacts::{RetainedArtifact, forward_records, records},
    fixtures::FixtureInventory,
};
use kamerton_tensorpack::encode_tensorpack;

pub(super) fn execute(
    inventory: &FixtureInventory,
    declaration: &ProtocolJsonValue,
    execution: &ExecutionConfiguration,
) -> Result<Vec<Vec<u8>>, String> {
    let mut manifests = super::sources::manifests(inventory, declaration, 1)?;
    let manifest = manifests.remove(0);
    let configuration = super::sources::configuration(inventory, &manifest, execution)?;
    let model = *configuration.model_configuration();
    let batch = configuration
        .workload_configuration()
        .ok_or("workload absent")?
        .batch_size() as usize;
    let parameters = RetainedArtifact::load(inventory, &manifest, "initial_parameters")?;
    let parameters = Parameters::capture(
        model,
        &parameters.bytes,
        parameters.bytes.len() as u64,
        parameters.reference.sha256(),
    )
    .map_err(|error| error.to_string())?;
    let mut engine = crate::runner::compose_engine(parameters, configuration, 1)
        .map_err(|error| error.to_string())?;
    let input = RetainedArtifact::load(inventory, &manifest, "logical_input")?;
    let target = RetainedArtifact::load(inventory, &manifest, "logical_target")?;
    let values =
        super::sources::binary32(&input, "input", &[batch as u64, model.input_width() as u64])?;
    let target_values = super::sources::binary32(
        &target,
        "target",
        &[batch as u64, model.output_width() as u64],
    )?;
    engine
        .forward(values, batch, input.reference.sha256())
        .map_err(|error| error.to_string())?;
    let forward = forward_records(
        &engine.dump_cache().map_err(|error| error.to_string())?,
        model.block_count(),
        "prediction",
    )?;
    let backward = engine
        .backward(
            Target::MeanSquaredError(&target_values),
            input.reference.sha256(),
        )
        .map_err(|error| error.to_string())?;
    let output = super::super::tensors::backward(&backward).map_err(|error| error.to_string())?;
    let gradients = backward
        .gradients()
        .dump()
        .map_err(|error| error.to_string())?;
    let mut backward_records = records(&output)?;
    backward_records.extend(records(&gradients)?);
    let backward = encode_tensorpack(backward_records).map_err(|error| error.to_string())?;
    if engine.forward_state().is_some() {
        return Err("native graph authority was not consumed".into());
    }
    Ok(vec![forward, backward])
}
