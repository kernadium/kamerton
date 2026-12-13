//! Complete graph observations through ordinary actual forward, cache publication and one-use reverse.

use super::super::forward::forward_tensors::ForwardTarget;
use super::selftest_case::{self, RetainedArtifact};
use super::selftest_fixture::{FixtureInventory, array, field, json, text};
use crate::engine;
use kamerton_contracts::v1::ProtocolJsonValue;
use kamerton_host_runner::selftest::artifacts::forward_records;
#[cfg(test)]
use kamerton_tensorpack::TensorRecord;
use kamerton_tensorpack::encode_tensorpack;

#[cfg(test)]
mod when_retained_graph_is_executed_tests;

pub(in crate::runner) struct GraphObservation {
    pub(in crate::runner) mode: String,
    pub(in crate::runner) forward: Vec<u8>,
    pub(in crate::runner) backward: Vec<u8>,
}

#[cfg(test)]
pub(in crate::runner) fn execute(
    inventory: &FixtureInventory,
) -> Result<Vec<GraphObservation>, String> {
    inventory
        .route_rows("graph_case1a_forward_backward")?
        .iter()
        .map(|row| run(inventory, row))
        .collect()
}

pub(in crate::runner) fn run(
    inventory: &FixtureInventory,
    row: &ProtocolJsonValue,
) -> Result<GraphObservation, String> {
    let input = json(inventory.bytes(text(field(row, "input_sha256")?)?)?)?;
    let mode = text(field(&input, "numeric_mode")?)?;
    let sources = array(field(&input, "source_case_manifests")?)?;
    if sources.len() != 1 {
        return Err("rust_educational graph source closure differs".into());
    }
    let manifest = json(inventory.reference_bytes(&sources[0])?)?;
    if text(field(&manifest, "numeric_mode")?)? != mode {
        return Err("rust_educational graph manifest numeric mode differs".into());
    }
    run_case(inventory, &manifest)
}

pub(in crate::runner) fn run_case(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
) -> Result<GraphObservation, String> {
    let mode = text(field(manifest, "numeric_mode")?)?;
    let configuration = selftest_case::configuration(inventory, manifest)?;
    let parameters = RetainedArtifact::load(inventory, manifest, "initial_parameters")?;
    let mut owner = engine::capture_parameters(
        configuration.model_configuration(),
        &parameters.bytes,
        parameters.bytes.len() as u64,
        parameters.reference.sha256(),
    )
    .map_err(|error| error.to_string())?;
    let input = selftest_case::tensor(inventory, manifest, "logical_input")?;
    let target = selftest_case::target(inventory, manifest, &configuration)?;
    let target_view = target.view().map_err(|error| error.to_string())?;
    let batch = super::super::optimizer::optimizer_phase_identity::OptimizerPhaseIdentity::capture(
        &configuration,
        owner.parameter_registry(),
        &input.view().map_err(|error| error.to_string())?,
        &target_view,
    )
    .map_err(|error| error.to_string())?;
    let result = engine::forward(
        &mut owner,
        *configuration
            .workload_configuration()
            .ok_or("workload absent")?,
        &input.view().map_err(|error| error.to_string())?,
        batch.batch_identity(),
        selftest_case::profile(mode)?,
    )
    .map_err(|error| error.to_string())?;
    let cache = engine::dump_activation_cache(&owner, &result, &configuration)
        .map_err(|error| error.to_string())?;
    let output_name = match &target {
        ForwardTarget::MeanSquaredError(_) => "prediction",
        ForwardTarget::SoftmaxCrossEntropy(_) => "logits",
    };
    let forward = forward_records(
        &cache,
        configuration.model_configuration().block_count(),
        output_name,
    )?;
    let reverse = engine::backward(&mut owner, &result, &target_view, batch.batch_identity())
        .map_err(|error| error.to_string())?;
    let output = super::super::backward::backward_artifacts::backward_output(&reverse)
        .map_err(|error| error.to_string())?;
    let gradients = super::super::backward::backward_artifacts::gradient_snapshot(&reverse)
        .map_err(|error| error.to_string())?;
    let mut records = selftest_case::records(&output)?;
    records.extend(selftest_case::records(&gradients)?);
    let backward = encode_tensorpack(records).map_err(|error| error.to_string())?;
    require_complete(inventory, manifest, &forward, &backward)?;
    if owner.activation_cache().is_some() {
        return Err("rust_educational graph authority was not consumed".into());
    }
    Ok(GraphObservation {
        mode: mode.into(),
        forward,
        backward,
    })
}

pub(in crate::runner) fn require_complete(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    forward: &[u8],
    backward: &[u8],
) -> Result<(), String> {
    for (role, observed) in [
        ("phase01_expected_forward", forward),
        ("phase01_expected_backward", backward),
    ] {
        let expected = RetainedArtifact::load(inventory, manifest, role)?;
        selftest_case::require_inventory(&expected.bytes, observed)?;
    }
    Ok(())
}
