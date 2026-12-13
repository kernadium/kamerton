//! Rebuild native retained owners exclusively from decoded stored tensors, never graph recomputation.

use super::super::InitializedEngine;
use super::super::graph_execution::graph_state::{
    BlockForwardState, ComputeParameterRegistry, ForwardState, OutputProjection,
};
use super::cache_error::CacheArtifactError;
use super::cache_tensor::{CacheElement, take};
use crate::configuration::WorkloadConfiguration;
use crate::kernels::{DenseForwardResult, MatrixMultiplicationResult, RmsNormForwardResult};
use kamerton_tensorpack::TensorRecord;
use std::collections::BTreeMap;

pub(in crate::engine) fn restore<Element: CacheElement>(
    engine: &InitializedEngine,
    workload: WorkloadConfiguration,
    batch: &str,
    records: &mut BTreeMap<String, TensorRecord>,
) -> Result<ForwardState<Element>, CacheArtifactError> {
    let model = engine.model_configuration();
    let batch_size = workload.batch_size() as u64;
    let width = model.model_width() as u64;
    let mut blocks = Vec::new();
    let compute_input = take(records, "input", &[batch_size, model.input_width() as u64])?;
    let input_projection = MatrixMultiplicationResult::restore(take(
        records,
        "input_projection",
        &[batch_size, width],
    )?);
    for block_number in 0..model.block_count() as usize {
        let prefix = format!("blocks.{block_number:08}.");
        let normalization = normalization(records, &prefix, batch_size, width)?;
        let projected = [batch_size, model.intermediate_width() as u64];
        blocks.push(BlockForwardState {
            block_number,
            normalization,
            up_projection: MatrixMultiplicationResult::restore(take(
                records,
                &format!("{prefix}up_projection"),
                &projected,
            )?),
            gate_projection: MatrixMultiplicationResult::restore(take(
                records,
                &format!("{prefix}gate_projection"),
                &projected,
            )?),
            gated_activation: take(records, &format!("{prefix}gated_activation"), &projected)?,
            next_residual_stream: take(
                records,
                &format!("{prefix}residual"),
                &[batch_size, width],
            )?,
        });
    }
    let final_normalization = normalization(records, "final.", batch_size, width)?;
    let output = take(
        records,
        "output",
        &[batch_size, model.output_width() as u64],
    )?;
    let output_projection = if model.output_bias() {
        OutputProjection::Dense(DenseForwardResult::restore(output))
    } else {
        OutputProjection::Matrix(MatrixMultiplicationResult::restore(output))
    };
    if !records.is_empty() {
        return Err(CacheArtifactError::format("unknown cache records"));
    }
    Ok(ForwardState {
        workload,
        parameter_generation_id: engine.parameter_generation_id().to_owned(),
        batch_identity: batch.to_owned(),
        profile: Element::EXECUTION_PROFILE,
        // Only explicit master parameters are materialized to compute storage; no graph operator executes.
        compute_parameters: ComputeParameterRegistry::materialize(engine.parameter_registry())?,
        compute_input,
        input_projection,
        blocks: blocks.into_boxed_slice(),
        final_normalization,
        output_projection,
    })
}

fn normalization<Element: CacheElement>(
    records: &mut BTreeMap<String, TensorRecord>,
    prefix: &str,
    batch: u64,
    width: u64,
) -> Result<RmsNormForwardResult<Element>, CacheArtifactError> {
    Ok(RmsNormForwardResult::restore(
        take(records, &format!("{prefix}normalized"), &[batch, width])?,
        take(records, &format!("{prefix}mean_square"), &[batch])?,
        take(records, &format!("{prefix}inverse_rms"), &[batch])?,
    ))
}
