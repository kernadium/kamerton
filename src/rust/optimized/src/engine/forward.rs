//! Complete residual graph over merged role inventory and logical store laws.

use super::graph_state::{BlockState, GraphActivations};
use super::{Engine, EngineError, ForwardState, LogicalTensor};

pub(super) fn evaluate(
    engine: &Engine,
    input: Vec<f32>,
    batch_size: usize,
    batch_identity: &str,
) -> Result<ForwardState, EngineError> {
    let model = engine.model();
    let input_identity =
        super::content_identity::input(&input, batch_size, model.input_width() as usize)?;
    let input = LogicalTensor::store(
        input,
        batch_size,
        model.input_width() as usize,
        engine.profile,
    )?;
    let activations = evaluate_activations(engine, &input)?;
    Ok(ForwardState {
        projection_contraction_route: super::ProjectionContractionRoute::AscendingK,
        input_identity,
        generation: engine.parameters.registry.generation_id().to_owned(),
        batch_identity: batch_identity.to_owned(),
        input,
        streams: activations.streams,
        blocks: activations.blocks,
        final_normalized: activations.final_normalized,
        final_reciprocal: activations.final_reciprocal,
        final_mean_square: activations.final_mean_square,
        output: activations.output,
    })
}

pub(super) fn evaluate_activations(
    engine: &Engine,
    input: &LogicalTensor,
) -> Result<GraphActivations, EngineError> {
    let model = engine.model();
    let mut streams = vec![project(engine, input, 0, None)?];
    let mut blocks = Vec::new();
    for block in 0..model.block_count() as usize {
        let entering = streams.last().ok_or(EngineError::Shape)?;
        let (block_state, next) = evaluate_block(engine, entering, block)?;
        blocks.push(block_state);
        streams.push(next);
    }
    let last = streams.last().ok_or(EngineError::Shape)?;
    let (normalization, output) = finish(PredictionHead::new(engine)?, last)?;
    Ok(GraphActivations {
        streams,
        blocks,
        final_normalized: normalization.normalized,
        final_reciprocal: normalization.reciprocal,
        final_mean_square: normalization.mean_square,
        output,
    })
}

// The head receives only the already-wide bias, never its master or BF16 compute store.
// This ownership boundary prevents per-forward bias preparation in finish.
struct PredictionHead<'a> {
    scale: &'a LogicalTensor,
    weights: &'a LogicalTensor,
    packed_weights: Option<&'a crate::kernels::PackedBFloat16Panel>,
    wide_bias: Option<&'a [f32]>,
    epsilon: f64,
    profile: super::ComputeProfile,
    execution: crate::kernels::MatrixProductExecution,
}

impl<'a> PredictionHead<'a> {
    fn new(engine: &'a Engine) -> Result<Self, EngineError> {
        let scale = 1 + 4 * engine.model().block_count() as usize;
        Ok(Self {
            scale: engine
                .compute_parameters
                .get(scale)
                .ok_or(EngineError::Shape)?,
            weights: engine
                .compute_parameters
                .get(scale + 1)
                .ok_or(EngineError::Shape)?,
            packed_weights: engine
                .packed_weights
                .get(scale + 1)
                .and_then(Option::as_ref),
            wide_bias: engine.compute_bias.as_deref(),
            epsilon: engine.model().rms_epsilon(),
            profile: engine.profile,
            execution: engine.execution.clone(),
        })
    }
}

fn finish(
    head: PredictionHead<'_>,
    last: &LogicalTensor,
) -> Result<(super::normalization::ForwardNormalization, LogicalTensor), EngineError> {
    let normalization = super::normalization::forward(
        last,
        head.scale,
        head.epsilon,
        head.profile,
        head.execution.clone(),
    )?;
    let values = normalization.normalized.projection_packed(
        head.weights,
        head.packed_weights,
        head.wide_bias,
        head.execution.clone(),
    )?;
    let output = LogicalTensor::store_with_execution(
        values,
        last.shape().0,
        head.weights.shape().0,
        head.profile,
        true,
        &head.execution,
    )?;
    Ok((normalization, output))
}

fn evaluate_block(
    engine: &Engine,
    entering: &LogicalTensor,
    block: usize,
) -> Result<(BlockState, LogicalTensor), EngineError> {
    let offset = 1 + 4 * block;
    let super::normalization::ForwardNormalization {
        normalized,
        mean_square,
        reciprocal,
    } = super::normalization::forward(
        entering,
        &engine.compute_parameters[offset],
        engine.model().rms_epsilon(),
        engine.profile,
        engine.execution.clone(),
    )?;
    let up = project(engine, &normalized, offset + 1, None)?;
    let gate = project(engine, &normalized, offset + 2, None)?;
    // GRAPH-001: both projections store before SwiGLU; gate nonlinearity is not a
    // pre-store epilogue fusion.
    let gated =
        up.combine_with_execution(&gate, engine.profile, &engine.execution, gated_product)?;
    let down = project(engine, &gated, offset + 3, None)?;
    let next =
        entering.combine_with_execution(&down, engine.profile, &engine.execution, residual_sum)?;
    let state = BlockState {
        normalized,
        mean_square,
        reciprocal,
        up,
        gate,
        gated,
        down,
    };
    Ok((state, next))
}

fn gated_product(up: f32, gate: f32) -> f32 {
    let sigmoid = 1.0 / (1.0 + (-gate).exp());
    up * (gate * sigmoid)
}

fn residual_sum(left: f32, right: f32) -> f32 {
    left + right
}

pub(super) struct BlockDestinations<'scratch> {
    pub(super) normalized_or_down: &'scratch mut LogicalTensor,
    pub(super) up_or_gated: &'scratch mut LogicalTensor,
    pub(super) gate: &'scratch mut LogicalTensor,
    pub(super) next: &'scratch mut LogicalTensor,
    pub(super) wide: &'scratch mut [f32],
}

pub(super) fn evaluate_block_into(
    engine: &Engine,
    entering: &LogicalTensor,
    block: usize,
    statistics: &mut super::normalization::ForwardStatistics,
    destinations: BlockDestinations<'_>,
) -> Result<(), EngineError> {
    let BlockDestinations {
        normalized_or_down,
        up_or_gated,
        gate,
        next,
        wide,
    } = destinations;
    let offset = 1 + 4 * block;
    let stream_count = entering.shape().0 * entering.shape().1;
    let intermediate_count = up_or_gated.shape().0 * up_or_gated.shape().1;
    super::normalization::forward_into(
        entering,
        &engine.compute_parameters[offset],
        engine.model().rms_epsilon(),
        engine.execution.clone(),
        statistics,
        &mut wide[..stream_count],
        normalized_or_down,
    )?;
    project_into(
        engine,
        normalized_or_down,
        offset + 1,
        None,
        up_or_gated,
        &mut wide[..intermediate_count],
    )?;
    project_into(
        engine,
        normalized_or_down,
        offset + 2,
        None,
        gate,
        &mut wide[..intermediate_count],
    )?;
    // Both original projection stores completed. The up values now become gated storage.
    up_or_gated.combine_values_with_execution(
        gate,
        &mut wide[..intermediate_count],
        &engine.execution,
        gated_product,
    )?;
    up_or_gated.store_values_with_execution(
        &wide[..intermediate_count],
        false,
        &engine.execution,
    )?;
    // Normalized values have no remaining prediction consumer; retain the separate down store.
    project_into(
        engine,
        up_or_gated,
        offset + 3,
        None,
        normalized_or_down,
        &mut wide[..stream_count],
    )?;
    entering.combine_values_with_execution(
        normalized_or_down,
        &mut wide[..stream_count],
        &engine.execution,
        residual_sum,
    )?;
    next.store_values_with_execution(&wide[..stream_count], false, &engine.execution)
}

pub(super) struct HeadDestinations<'scratch> {
    pub(super) normalized: &'scratch mut LogicalTensor,
    pub(super) output: &'scratch mut LogicalTensor,
    pub(super) wide: &'scratch mut [f32],
}

pub(super) fn finish_into(
    engine: &Engine,
    last: &LogicalTensor,
    statistics: &mut super::normalization::ForwardStatistics,
    destinations: HeadDestinations<'_>,
) -> Result<(), EngineError> {
    let head = PredictionHead::new(engine)?;
    let HeadDestinations {
        normalized,
        output,
        wide,
    } = destinations;
    let input_count = last.shape().0 * last.shape().1;
    super::normalization::forward_into(
        last,
        head.scale,
        head.epsilon,
        head.execution.clone(),
        statistics,
        &mut wide[..input_count],
        normalized,
    )?;
    let output_count = output.shape().0 * output.shape().1;
    normalized.projection_packed_into(
        head.weights,
        head.packed_weights,
        head.wide_bias,
        head.execution.clone(),
        &mut wide[..output_count],
    )?;
    output.store_values_with_execution(&wide[..output_count], true, &head.execution)
}

pub(super) fn project_into(
    engine: &Engine,
    input: &LogicalTensor,
    parameter: usize,
    bias: Option<&[f32]>,
    output: &mut LogicalTensor,
    wide: &mut [f32],
) -> Result<(), EngineError> {
    let weights = engine
        .compute_parameters
        .get(parameter)
        .ok_or(EngineError::Shape)?;
    let packed = engine
        .packed_weights
        .get(parameter)
        .and_then(Option::as_ref);
    input.projection_packed_into(weights, packed, bias, engine.execution.clone(), wide)?;
    output.store_values_with_execution(wide, true, &engine.execution)
}

fn project(
    engine: &Engine,
    input: &LogicalTensor,
    parameter: usize,
    bias: Option<&[f32]>,
) -> Result<LogicalTensor, EngineError> {
    let weights = engine
        .compute_parameters
        .get(parameter)
        .ok_or(EngineError::Shape)?;
    let packed = engine
        .packed_weights
        .get(parameter)
        .and_then(Option::as_ref);
    let values = input.projection_packed(weights, packed, bias, engine.execution.clone())?;
    LogicalTensor::store_with_execution(
        values,
        input.shape().0,
        weights.shape().0,
        engine.profile,
        true,
        &engine.execution,
    )
}
