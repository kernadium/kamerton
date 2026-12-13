//! Engine-owned closed record projection of actual retained forward tensors.

use super::super::graph_execution::graph_state::ForwardState;
use super::cache_error::CacheArtifactError;
use super::cache_tensor::{CacheElement, metadata, record};
use crate::kernels::RmsNormForwardResult;
use kamerton_tensorpack::TensorRecord;

pub(in crate::engine) fn encode<Element: CacheElement>(
    state: &ForwardState<Element>,
    configuration_sha256: &str,
    fingerprint: &str,
) -> Result<Vec<TensorRecord>, CacheArtifactError> {
    let mut records = Vec::new();
    for (name, value) in [
        ("metadata.snapshot_type", "activation_cache_v1"),
        ("metadata.configuration_sha256", configuration_sha256),
        (
            "metadata.parameter_generation_id",
            state.parameter_generation_id.as_str(),
        ),
        ("metadata.parameter_fingerprint_sha256", fingerprint),
        ("metadata.batch_identity", state.batch_identity.as_str()),
    ] {
        records.push(metadata(name, value.as_bytes())?);
    }
    records.push(record("input", &state.compute_input)?);
    records.push(record("input_projection", state.input_projection.result())?);
    for block in &state.blocks {
        let prefix = format!("blocks.{:08}.", block.block_number);
        normalization(&mut records, &prefix, &block.normalization)?;
        records.push(record(
            &format!("{prefix}up_projection"),
            block.up_projection.result(),
        )?);
        records.push(record(
            &format!("{prefix}gate_projection"),
            block.gate_projection.result(),
        )?);
        records.push(record(
            &format!("{prefix}gated_activation"),
            &block.gated_activation,
        )?);
        records.push(record(
            &format!("{prefix}residual"),
            &block.next_residual_stream,
        )?);
    }
    normalization(&mut records, "final.", &state.final_normalization)?;
    records.push(record("output", state.output_projection.result())?);
    Ok(records)
}

fn normalization<Element: CacheElement>(
    records: &mut Vec<TensorRecord>,
    prefix: &str,
    normalization: &RmsNormForwardResult<Element>,
) -> Result<(), CacheArtifactError> {
    records.push(record(
        &format!("{prefix}normalized"),
        normalization.normalized(),
    )?);
    records.push(record(
        &format!("{prefix}mean_square"),
        normalization.mean_square(),
    )?);
    records.push(record(
        &format!("{prefix}inverse_rms"),
        normalization.inverse_root_mean_square(),
    )?);
    Ok(())
}
