//! Fresh process-local cache bindings to restored allocations; only port recording, no kernels.

use super::super::graph_execution::graph_state::ForwardState;
use super::super::{ActivationCache, ParameterRegistry};
use super::cache_error::CacheArtifactError;
use crate::kernels::activation_cache::activation_cache_port::sealed::Sealed;
use crate::kernels::{KernelStorage, OperatorError};

pub(in crate::engine) fn bind<Element: KernelStorage>(
    parameters: &ParameterRegistry,
    state: &ForwardState<Element>,
    bias: bool,
) -> Result<ActivationCache, CacheArtifactError> {
    let mut cache = ActivationCache::new(parameters, &state.batch_identity)
        .map_err(CacheArtifactError::format)?;
    let generation = &state.parameter_generation_id;
    let batch = &state.batch_identity;
    for block in &state.blocks {
        let prefix = format!("blocks.{:08}.", block.block_number);
        cache.record_rms_norm(
            generation,
            batch,
            &format!("{prefix}normalization"),
            &view(state.residual_stream(block.block_number)?)?,
            &view(
                state
                    .compute_parameters
                    .get(&format!("{prefix}normalization_scale"))?,
            )?,
            &view(block.normalization.inverse_root_mean_square())?,
        )?;
        cache.record_swiglu(
            generation,
            batch,
            &format!("{prefix}swiglu"),
            &view(block.up_projection.result())?,
            &view(block.gate_projection.result())?,
        )?;
    }
    cache.record_rms_norm(
        generation,
        batch,
        "final_normalization",
        &view(state.final_residual_stream()?)?,
        &view(
            state
                .compute_parameters
                .get("final_normalization.normalization_scale")?,
        )?,
        &view(state.final_normalization.inverse_root_mean_square())?,
    )?;
    if bias {
        cache.record_dense(
            generation,
            batch,
            "output_projection",
            &view(state.final_normalization.normalized())?,
        )?;
    }
    Ok(cache)
}

fn view<Element: KernelStorage>(
    tensor: &crate::data_type::Tensor<Element>,
) -> Result<crate::data_type::TensorView<'_, Element>, OperatorError> {
    tensor
        .view()
        .map_err(|_| OperatorError::UnsupportedViewOrDType)
}
