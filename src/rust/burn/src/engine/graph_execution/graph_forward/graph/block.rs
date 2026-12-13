//! Original residual block execution with optional primitive-cache capture.

use burn::tensor::{FloatDType, Tensor};

use super::super::BurnGraphForwardError;
use super::{GraphBuilder, GraphDimensions};
use crate::engine::rms_norm_training::build_stored_rms_norm_graph_with_prepared_scale;
use crate::engine::swiglu::activate_stored;

pub(super) fn execute_block(
    graph: &mut GraphBuilder<'_>,
    residual_stream: Tensor<2>,
    block_number: usize,
    dimensions: GraphDimensions,
    rms_epsilon: f32,
) -> Result<Tensor<2>, BurnGraphForwardError> {
    // h_next = store(h + Down(store(Up(RMSNorm(h)) * SiLU(Gate(RMSNorm(h)))))).
    // Keep the original projection order and every selected activation-store boundary.
    let prefix = format!("blocks.{block_number:08}.");
    let scale = graph.rank_one(
        &format!("{prefix}normalization_scale"),
        [dimensions.model_width],
    )?;
    let normalization = build_stored_rms_norm_graph_with_prepared_scale(
        residual_stream.clone(),
        scale,
        rms_epsilon,
        crate::engine::rms_norm_training::RmsPreparation {
            scale: graph.prepared_vector(&format!("{prefix}normalization_scale"))?,
            cache: graph.cache_tape.as_mut(),
            prefix: &format!("{prefix}normalization"),
        },
    );
    graph.record(&format!("{prefix}normalization"))?;
    let up_weight = graph.rank_two(
        &format!("{prefix}up_projection.weight"),
        [dimensions.intermediate_width, dimensions.model_width],
    )?;
    let gate_weight = graph.rank_two(
        &format!("{prefix}gate_projection.weight"),
        [dimensions.intermediate_width, dimensions.model_width],
    )?;
    let up_projection = graph.project(
        normalization.normalized.clone(),
        up_weight,
        &format!("{prefix}up_projection"),
    )?;
    let gate_projection = graph.project(
        normalization.normalized,
        gate_weight,
        &format!("{prefix}gate_projection"),
    )?;
    let retained_gate = graph
        .diagnostic_blocks
        .as_ref()
        .map(|_| gate_projection.clone());
    let gated_activation = activate_stored(up_projection, gate_projection);
    if let Some(cache) = &mut graph.cache_tape {
        cache.matrix(&format!("{prefix}gated_activation"), &gated_activation);
    }
    graph.record(&format!("{prefix}silu"))?;
    graph.record(&format!("{prefix}swiglu"))?;
    let down_weight = graph.rank_two(
        &format!("{prefix}down_projection.weight"),
        [dimensions.model_width, dimensions.intermediate_width],
    )?;
    let retained_activation = graph
        .diagnostic_blocks
        .as_ref()
        .map(|_| gated_activation.clone());
    let down_projection = graph.project(
        gated_activation,
        down_weight,
        &format!("{prefix}down_projection"),
    )?;
    let residual_output = residual_merge(graph, residual_stream, down_projection, &prefix);
    if let (Some(blocks), Some(activation), Some(gate_preactivation)) = (
        &mut graph.diagnostic_blocks,
        retained_activation,
        retained_gate,
    ) {
        blocks.push(crate::engine::diagnostic_tape::DiagnosticBlockTape {
            activation,
            gate_preactivation,
            residual_output: residual_output.clone(),
        });
    }
    Ok(residual_output)
}

fn residual_merge(
    graph: &mut GraphBuilder<'_>,
    residual_stream: Tensor<2>,
    down_projection: Tensor<2>,
    prefix: &str,
) -> Tensor<2> {
    // Widen two already-stored operands exactly, add in FP32, then store once.
    let wide_residual_stream = residual_stream.cast(FloatDType::F32);
    let wide_down_projection = down_projection.cast(FloatDType::F32);
    let wide_residual_output = wide_residual_stream.clone() + wide_down_projection.clone();
    let residual_output = wide_residual_output
        .clone()
        .cast(graph.engine.compute_dtype());
    if let Some(cache) = &mut graph.cache_tape {
        cache.matrix(
            &format!("{prefix}wide_residual_stream"),
            &wide_residual_stream,
        );
        cache.matrix(
            &format!("{prefix}wide_down_projection"),
            &wide_down_projection,
        );
        cache.matrix(
            &format!("{prefix}wide_residual_output"),
            &wide_residual_output,
        );
        cache.matrix(&format!("{prefix}next_residual_stream"), &residual_output);
    }
    residual_output
}
