//! Reverse graph with independent output ownership and stable contraction association.

use super::graph_state::BorrowedForwardState;
use super::{BackwardResult, Engine, EngineError, ForwardState, Gradients, LogicalTensor, Target};
use crate::kernels::{MatrixProductExecution, column_sums};
use kamerton_configuration::ParameterShapePlan;

#[cfg(test)]
mod when_bias_gradients_are_partitioned_tests;

pub(super) fn evaluate(
    engine: &Engine,
    state: &ForwardState,
    target: Target<'_>,
) -> Result<BackwardResult, EngineError> {
    evaluate_borrowed(engine, state.as_borrowed(), target)
}

pub(super) fn evaluate_borrowed(
    engine: &Engine,
    state: BorrowedForwardState<'_>,
    target: Target<'_>,
) -> Result<BackwardResult, EngineError> {
    super::loss::require_configured_target(&engine.configuration, target)?;
    let target_identity =
        super::content_identity::target(target, state.output.shape().0, state.output.shape().1)?;
    let (loss, output_gradient) =
        super::loss::evaluate(state.output, target, engine.profile, &engine.execution)?;
    let plan = ParameterShapePlan::new(&engine.model());
    let mut gradients = Gradients {
        configuration_sha256: engine.configuration.configuration_sha256().to_owned(),
        input: state.input_identity.clone(),
        target: target_identity,
        plan,
        generation: state.generation.to_owned(),
        batch_identity: state.batch_identity.to_owned(),
        values: (0..plan.parameter_count()).map(|_| Vec::new()).collect(),
    };
    let final_scale = 1 + 4 * engine.model().block_count() as usize;
    let mut gradient = projection(
        engine,
        &output_gradient,
        state.final_normalized,
        final_scale + 1,
        &mut gradients,
    )?;
    if engine.model().output_bias() {
        gradients.values[final_scale + 2] = bias_gradient(&output_gradient, &engine.execution)?;
    }
    let normalized = super::normalization::backward(
        super::normalization::BackwardInputs {
            input: state.streams.last().ok_or(EngineError::Shape)?,
            scale: &engine.compute_parameters[final_scale],
            reciprocal: state.final_reciprocal,
            gradient: &gradient,
        },
        engine.profile,
        engine.execution.clone(),
    )?;
    gradient = normalized.input_gradient;
    gradients.values[final_scale] = normalized.scale_gradient;
    for block in (0..engine.model().block_count() as usize).rev() {
        gradient = block_backward(engine, &state, block, gradient, &mut gradients)?;
    }
    let input_gradient = projection(engine, &gradient, state.input, 0, &mut gradients)?;
    if gradients
        .values
        .iter()
        .any(|values| values.iter().any(|value| !value.is_finite()))
    {
        return Err(EngineError::NonFinite);
    }
    Ok(BackwardResult {
        loss,
        input_gradient,
        gradients,
    })
}

fn block_backward(
    engine: &Engine,
    state: &BorrowedForwardState<'_>,
    block: usize,
    gradient: LogicalTensor,
    gradients: &mut Gradients,
) -> Result<LogicalTensor, EngineError> {
    let offset = 1 + 4 * block;
    let forward = &state.blocks[block];
    let gated_gradient = projection(engine, &gradient, &forward.gated, offset + 3, gradients)?;
    // SwiGLU U*SiLU(G): dU = dY*G*sigmoid(G),
    // dG = dY*U*sigmoid(G)*(1+G*(1-sigmoid(G))). Each output stores once.
    let up_gradient = gated_gradient.combine_with_execution(
        &forward.gate,
        engine.profile,
        &engine.execution,
        |gradient, gate| gradient * (gate / (1.0 + (-gate).exp())),
    )?;
    let (rows, columns) = forward.gate.shape();
    let gate_plan = super::logical_tensor::elementwise_row_plan(rows, columns, &engine.execution)?;
    let mut gate_values = super::logical_tensor::allocate_values(rows * columns, 0.0_f32)?;
    engine
        .execution
        .for_each(gate_plan, &mut gate_values, |partition, destination| {
            let start = partition.first_row * columns;
            for (offset, slot) in destination.iter_mut().enumerate() {
                let index = start + offset;
                let gate = forward.gate.load(index);
                let sigmoid = 1.0 / (1.0 + (-gate).exp());
                let derivative = sigmoid * (1.0 + gate * (1.0 - sigmoid));
                *slot = gated_gradient.load(index) * forward.up.load(index) * derivative;
            }
        })?;
    let gate_gradient = LogicalTensor::store_with_execution(
        gate_values,
        rows,
        columns,
        engine.profile,
        false,
        &engine.execution,
    )?;
    let up_input = projection(
        engine,
        &up_gradient,
        &forward.normalized,
        offset + 1,
        gradients,
    )?;
    let gate_input = projection(
        engine,
        &gate_gradient,
        &forward.normalized,
        offset + 2,
        gradients,
    )?;
    let normalized_gradient = up_input.combine_with_execution(
        &gate_input,
        engine.profile,
        &engine.execution,
        |left, right| left + right,
    )?;
    let residual_gradient = super::normalization::backward(
        super::normalization::BackwardInputs {
            input: &state.streams[block],
            scale: &engine.compute_parameters[offset],
            reciprocal: &forward.reciprocal,
            gradient: &normalized_gradient,
        },
        engine.profile,
        engine.execution.clone(),
    )?;
    gradients.values[offset] = residual_gradient.scale_gradient;
    gradient.combine_with_execution(
        &residual_gradient.input_gradient,
        engine.profile,
        &engine.execution,
        |left, right| left + right,
    )
}

fn projection(
    engine: &Engine,
    gradient: &LogicalTensor,
    input: &LogicalTensor,
    parameter: usize,
    gradients: &mut Gradients,
) -> Result<LogicalTensor, EngineError> {
    let weights = &engine.compute_parameters[parameter];
    gradients.values[parameter] =
        gradient.product(input, true, false, None, engine.execution.clone())?;
    let values = gradient.product(weights, false, false, None, engine.execution.clone())?;
    LogicalTensor::store_with_execution(
        values,
        input.shape().0,
        input.shape().1,
        engine.profile,
        true,
        &engine.execution,
    )
}

fn bias_gradient(
    gradient: &LogicalTensor,
    execution: &MatrixProductExecution,
) -> Result<Vec<f32>, EngineError> {
    let (rows, columns) = gradient.shape();
    // GRAPH-001: dBias[column] = sum_rows(dOutput[row, column]). Each worker owns whole
    // columns, so every binary32 sum keeps the serial ascending-row order.
    let values = column_sums(rows, columns, execution, |row, column| {
        gradient.load(row * columns + column)
    })?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(EngineError::NonFinite);
    }
    Ok(values)
}
