//! Private exact graph reversal and complete gradient inventory assembly.

use std::collections::BTreeMap;

use cubecl::prelude::Client;
use kamerton_configuration::ModelConfiguration;

use super::super::forward_state::{
    BlockForwardState, ForwardState, PublishedTensor, ResidentTensor,
};
use super::super::gradient_registry::PendingGradient;
use super::super::graph_storage::GraphStorageDataType;
use super::super::reverse_diagnostic::{ReverseDiagnosticState, retain};
use super::super::{
    CubeClActivationCache, CubeClGradientRegistry, CubeClGraphBackwardError,
    CubeClParameterRegistry,
};
use super::operations::{
    ProjectionGradients, add_gradients, bias_gradient, consume_cache, gated_backward, parameter,
    residual_backward,
};
use super::reversal_input::reverse_input;
use super::rms::{RmsGradients, backward as rms_backward};
use super::shapes::{dense_shape, vector_shape};
use super::{CubeClGraphBackwardResult, loss, retained_projection};
use crate::graph_support::PassStatus;
use crate::host_boundary::HostTensorShape;
use crate::{CubeClGraphStage, CubeClGraphTensorRole};

/// The device a backward pass runs on and the status checks the pass launches there.
#[derive(Clone, Copy)]
pub(super) struct ReversalDevice<'pass> {
    pub(super) client: &'pass Client,
    pub(super) status: &'pass PassStatus,
}

/// Launches the whole reverse; the caller reads `device.status` when this returns.
pub(super) fn execute<Values, Loss>(
    device: ReversalDevice<'_>,
    parameters: &CubeClParameterRegistry,
    model: ModelConfiguration,
    state: &std::sync::Arc<ForwardState>,
    loss_result: loss::LossBackwardResult<Loss>,
    cache: (&mut CubeClActivationCache, bool),
    publish: impl Fn(
        &Client,
        &ResidentTensor,
        CubeClGraphStage,
    ) -> Result<Values, CubeClGraphBackwardError>,
) -> Result<CubeClGraphBackwardResult<Values, Loss>, CubeClGraphBackwardError> {
    let ReversalDevice { client, status } = device;
    let (cache, retain_diagnostics) = cache;
    let mut diagnostics = initial_diagnostics(
        retain_diagnostics,
        state.blocks.len(),
        &loss_result.prediction_gradient,
    )?;
    let block_context = BlockReversalContext {
        client,
        status,
        parameters,
        model,
        state,
        retain_diagnostics,
    };
    let mut gradients = BTreeMap::new();
    let (mut residual_gradient, final_gradient) = reverse_output(
        &block_context,
        loss_result.prediction_gradient,
        cache,
        &mut gradients,
    )?;
    if let Some(diagnostics) = diagnostics.as_mut() {
        diagnostics.layers[state.blocks.len()] = final_gradient;
        diagnostics.per_sample_losses = loss_result.per_sample_losses;
    }
    residual_gradient = round_block_gradient(client, status, state, residual_gradient)?;
    residual_gradient = reverse_blocks(
        &block_context,
        residual_gradient,
        cache,
        &mut gradients,
        &mut diagnostics,
    )?;
    let input_projection = reverse_input(client, status, model, state, &residual_gradient)?;
    add_gradient(
        &mut gradients,
        "input_projection.weight",
        input_projection.weight,
        CubeClGraphStage::DenseWeightGradient,
    )?;
    if !cache.is_consumed() {
        return Err(CubeClGraphBackwardError::RetainedStateMismatch);
    }
    let gradient_registry =
        CubeClGradientRegistry::from_named(client, parameters, gradients, &publish)?;
    let values = publish(
        client,
        &input_projection.input,
        CubeClGraphStage::DenseInputGradient,
    )?;
    let input_gradient = PublishedTensor::retained(input_projection.input, values);
    Ok(CubeClGraphBackwardResult {
        loss: loss_result.loss,
        input_gradient,
        gradient_registry,
        source_forward_state: std::sync::Arc::downgrade(state),
        diagnostics,
    })
}

fn initial_diagnostics(
    retain_diagnostics: bool,
    block_count: usize,
    prediction_gradient: &ResidentTensor,
) -> Result<Option<ReverseDiagnosticState>, CubeClGraphBackwardError> {
    let mut diagnostics = retain_diagnostics
        .then(|| ReverseDiagnosticState::new(block_count))
        .transpose()?;
    if let Some(diagnostics) = diagnostics.as_mut() {
        diagnostics.output_gradient = Some(retain(prediction_gradient));
    }
    Ok(diagnostics)
}

fn reverse_blocks(
    context: &BlockReversalContext<'_>,
    mut residual_gradient: ResidentTensor,
    cache: &mut CubeClActivationCache,
    gradients: &mut BTreeMap<String, PendingGradient>,
    diagnostics: &mut Option<ReverseDiagnosticState>,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    for block_number in (0..context.state.blocks.len()).rev() {
        if let Some(diagnostics) = diagnostics.as_mut() {
            diagnostics.layers[block_number] = Some(retain(&residual_gradient));
        }
        let (next_gradient, neuron_gradient) =
            reverse_block(context, block_number, residual_gradient, cache, gradients)?;
        if let Some(diagnostics) = diagnostics.as_mut() {
            diagnostics.neurons[block_number] = neuron_gradient;
        }
        residual_gradient = next_gradient;
    }
    Ok(residual_gradient)
}

fn round_block_gradient(
    client: &Client,
    status: &PassStatus,
    state: &ForwardState,
    gradient: ResidentTensor,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    let storage_data_type = state.input.storage_data_type();
    if gradient.storage_data_type() == storage_data_type {
        return Ok(gradient);
    }
    if storage_data_type != GraphStorageDataType::BFloat16
        || gradient.storage_data_type() != GraphStorageDataType::Binary32
    {
        return Err(CubeClGraphBackwardError::RetainedStateMismatch);
    }
    let host = HostTensorShape::new(gradient.shape(), CubeClGraphTensorRole::ResultGradient)?;
    let tensor = storage_data_type.round_binary32_in_pass(
        client,
        status,
        gradient.tensor(),
        host.dimensions(),
        CubeClGraphStage::ResidualStreamGradient,
    )?;
    Ok(ResidentTensor::new(
        gradient.shape().clone(),
        tensor,
        storage_data_type,
    ))
}

fn reverse_output(
    context: &BlockReversalContext<'_>,
    output_gradient: ResidentTensor,
    cache: &mut CubeClActivationCache,
    gradients: &mut BTreeMap<String, PendingGradient>,
) -> Result<(ResidentTensor, Option<ResidentTensor>), CubeClGraphBackwardError> {
    let (client, status, parameters, model, state) = (
        context.client,
        context.status,
        context.parameters,
        context.model,
        context.state,
    );
    if model.output_bias() {
        consume_cache(cache, "output_projection")?;
    }
    let output_shape = dense_shape(
        state.workload.batch_size(),
        model.model_width(),
        model.output_width(),
    )?;
    let mut output = retained_projection::execute(
        client,
        status,
        &state.final_normalization.normalized,
        state.output.compute_weight(),
        &output_gradient,
        &output_shape,
        state.final_normalization.normalized.storage_data_type(),
    )?;
    if model.output_bias() {
        parameter(parameters, "output_projection.bias", output_shape.bias())?;
        output.bias = Some(bias_gradient(
            client,
            status,
            &output_gradient,
            &output_shape,
        )?);
    }
    let output_input = add_projection_gradients(gradients, "output_projection", output)?;
    consume_cache(cache, "final_normalization")?;
    let final_residual = state
        .final_normalization_input()
        .ok_or(CubeClGraphBackwardError::RetainedStateMismatch)?;
    let scale_shape = vector_shape(model.model_width())?;
    let scale_name = "final_normalization.normalization_scale";
    parameter(parameters, scale_name, &scale_shape)?;
    let normalization = rms_backward(
        client,
        status,
        final_residual,
        &state.final_normalization.normalization_scale,
        &output_input,
        &state.final_normalization.inverse_root_mean_square,
    )?;
    add_gradient(
        gradients,
        scale_name,
        normalization.normalization_scale,
        CubeClGraphStage::RmsNormalizationScaleGradient,
    )?;
    let final_gradient = context.retain_diagnostics.then(|| retain(&output_input));
    Ok((normalization.residual_stream, final_gradient))
}

struct BlockReversalContext<'execution> {
    client: &'execution Client,
    status: &'execution PassStatus,
    parameters: &'execution CubeClParameterRegistry,
    model: ModelConfiguration,
    state: &'execution ForwardState,
    retain_diagnostics: bool,
}

fn reverse_block(
    context: &BlockReversalContext<'_>,
    block_number: usize,
    residual_gradient: ResidentTensor,
    cache: &mut CubeClActivationCache,
    gradients: &mut BTreeMap<String, PendingGradient>,
) -> Result<(ResidentTensor, Option<ResidentTensor>), CubeClGraphBackwardError> {
    let block = require_block(context.state, block_number)?;
    let prefix = format!("blocks.{block_number:08}");
    let activation_gradients =
        reverse_down_and_activations(context, block, &prefix, &residual_gradient, cache)?;
    let branch_shape = dense_shape(
        context.state.workload.batch_size(),
        context.model.model_width(),
        context.model.intermediate_width(),
    )?;
    let up_projection_name = format!("{prefix}.up_projection.weight");
    let up_projection_reverse = retained_projection::execute(
        context.client,
        context.status,
        &block.normalization.normalized,
        &block.up_projection_compute_weight,
        &activation_gradients.up_projection_gradient,
        &branch_shape,
        block.normalization.normalized.storage_data_type(),
    )?;
    let gate_projection_name = format!("{prefix}.gate_projection.weight");
    let gate_projection_reverse = retained_projection::execute(
        context.client,
        context.status,
        &block.normalization.normalized,
        &block.gate_projection_compute_weight,
        &activation_gradients.gate_projection_gradient,
        &branch_shape,
        block.normalization.normalized.storage_data_type(),
    )?;
    let normalized_gradient = add_gradients(
        context.client,
        context.status,
        &up_projection_reverse.input,
        &gate_projection_reverse.input,
        CubeClGraphStage::DenseInputGradient,
    )?;
    let (scale_name, normalization) =
        reverse_block_normalization(context, block_number, block, &normalized_gradient, cache)?;
    add_gradient(
        gradients,
        &scale_name,
        normalization.normalization_scale,
        CubeClGraphStage::RmsNormalizationScaleGradient,
    )?;
    add_gradient(
        gradients,
        &activation_gradients.down_projection_name,
        activation_gradients.down_projection_weight,
        CubeClGraphStage::DenseWeightGradient,
    )?;
    add_gradient(
        gradients,
        &up_projection_name,
        up_projection_reverse.weight,
        CubeClGraphStage::DenseWeightGradient,
    )?;
    add_gradient(
        gradients,
        &gate_projection_name,
        gate_projection_reverse.weight,
        CubeClGraphStage::DenseWeightGradient,
    )?;
    let residual = add_gradients(
        context.client,
        context.status,
        &activation_gradients.residual_bypass,
        &normalization.residual_stream,
        CubeClGraphStage::ResidualStreamGradient,
    )?;
    Ok((residual, activation_gradients.gated_activation_gradient))
}

fn reverse_block_normalization(
    context: &BlockReversalContext<'_>,
    block_number: usize,
    block: &BlockForwardState,
    normalized_gradient: &ResidentTensor,
    cache: &mut CubeClActivationCache,
) -> Result<(String, RmsGradients), CubeClGraphBackwardError> {
    let prefix = format!("blocks.{block_number:08}");
    consume_cache(cache, &format!("{prefix}.normalization"))?;
    let residual_stream = context
        .state
        .residual_stream(block_number)
        .ok_or(CubeClGraphBackwardError::RetainedStateMismatch)?;
    let scale_name = format!("{prefix}.normalization_scale");
    let scale_shape = vector_shape(context.model.model_width())?;
    parameter(context.parameters, &scale_name, &scale_shape)?;
    let gradients = rms_backward(
        context.client,
        context.status,
        residual_stream,
        &block.normalization.normalization_scale,
        normalized_gradient,
        &block.normalization.inverse_root_mean_square,
    )?;
    Ok((scale_name, gradients))
}

fn require_block(
    state: &ForwardState,
    block_number: usize,
) -> Result<&BlockForwardState, CubeClGraphBackwardError> {
    let block = state
        .blocks
        .get(block_number)
        .ok_or(CubeClGraphBackwardError::RetainedStateMismatch)?;
    if block.is_consistent(block_number, state.input.storage_data_type()) {
        Ok(block)
    } else {
        Err(CubeClGraphBackwardError::RetainedStateMismatch)
    }
}

struct BlockActivationGradients {
    residual_bypass: ResidentTensor,
    up_projection_gradient: ResidentTensor,
    gate_projection_gradient: ResidentTensor,
    down_projection_name: String,
    down_projection_weight: ResidentTensor,
    gated_activation_gradient: Option<ResidentTensor>,
}

fn reverse_down_and_activations(
    context: &BlockReversalContext<'_>,
    block: &BlockForwardState,
    prefix: &str,
    residual_gradient: &ResidentTensor,
    cache: &mut CubeClActivationCache,
) -> Result<BlockActivationGradients, CubeClGraphBackwardError> {
    let (residual_bypass, down_projection_gradient) =
        residual_backward(context.client, context.status, residual_gradient)?;
    let down_projection_shape = dense_shape(
        context.state.workload.batch_size(),
        context.model.intermediate_width(),
        context.model.model_width(),
    )?;
    let down_projection_name = format!("{prefix}.down_projection.weight");
    let down_projection_reverse = retained_projection::execute(
        context.client,
        context.status,
        &block.gated_activation,
        &block.down_projection_compute_weight,
        &down_projection_gradient,
        &down_projection_shape,
        block.gated_activation.storage_data_type(),
    )?;
    consume_cache(cache, &format!("{prefix}.swiglu"))?;
    consume_cache(cache, &format!("{prefix}.silu"))?;
    let gated = gated_backward(
        context.client,
        context.status,
        &block.up_projection,
        &block.gate_projection,
        &block.silu_gate,
        &down_projection_reverse.input,
    )?;
    Ok(BlockActivationGradients {
        residual_bypass,
        up_projection_gradient: gated.up_projection,
        gate_projection_gradient: gated.gate_projection,
        down_projection_name,
        down_projection_weight: down_projection_reverse.weight,
        gated_activation_gradient: context
            .retain_diagnostics
            .then(|| retain(&down_projection_reverse.input)),
    })
}

fn add_projection_gradients(
    gradients: &mut BTreeMap<String, PendingGradient>,
    prefix: &str,
    projection: ProjectionGradients,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    let ProjectionGradients {
        input,
        weight,
        bias,
    } = projection;
    add_gradient(
        gradients,
        &format!("{prefix}.weight"),
        weight,
        CubeClGraphStage::DenseWeightGradient,
    )?;
    if let Some(bias) = bias {
        add_gradient(
            gradients,
            &format!("{prefix}.bias"),
            bias,
            CubeClGraphStage::DenseBiasGradient,
        )?;
    }
    Ok(input)
}

fn add_gradient(
    gradients: &mut BTreeMap<String, PendingGradient>,
    canonical_name: &str,
    gradient: ResidentTensor,
    stage: CubeClGraphStage,
) -> Result<(), CubeClGraphBackwardError> {
    if gradients
        .insert(
            canonical_name.to_owned(),
            PendingGradient::new(gradient, stage),
        )
        .is_some()
    {
        Err(CubeClGraphBackwardError::GradientInventoryMismatch)
    } else {
        Ok(())
    }
}
