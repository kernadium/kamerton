//! Exact reverse GRAPH-001 orchestration and gradient registration.

use std::collections::BTreeMap;

use crate::configuration::ModelConfiguration;
use crate::data_type::Tensor;
use crate::kernels::{
    ActivationCacheInvocation, KernelStorage, OperatorError, dense_backward, matrix_backward,
    residual_backward, residual_forward, rms_norm_backward, swiglu_backward,
};

use super::super::diagnostics::reverse_diagnostic::ReverseDiagnosticSignals;
use super::super::{ActivationCache, GradientRegistry, ParameterRegistry};
use super::graph_forward::view;
use super::graph_loss::{GraphTarget, loss_backward};
use super::graph_state::{BlockForwardState, ForwardState};

pub(in crate::engine) struct GenericBackwardResult<Element: KernelStorage> {
    pub(in crate::engine) loss: Tensor<f32>,
    pub(in crate::engine) input_gradient: Tensor<Element>,
    pub(in crate::engine) gradient_registry: GradientRegistry,
    pub(in crate::engine) diagnostic_signals: Option<ReverseDiagnosticSignals<Element>>,
}

struct BackwardPass<'state, Element: KernelStorage> {
    state: &'state ForwardState<Element>,
    activation_cache: &'state mut ActivationCache,
    gradients: BTreeMap<String, Tensor<f32>>,
    diagnostic_signals: Option<ReverseDiagnosticSignals<Element>>,
}

pub(in crate::engine) fn execute<Element: KernelStorage>(
    model: ModelConfiguration,
    parameters: &ParameterRegistry,
    state: &ForwardState<Element>,
    target: &GraphTarget<'_>,
    activation_cache: &mut ActivationCache,
    retain_diagnostics: bool,
) -> Result<GenericBackwardResult<Element>, OperatorError> {
    let profile = state.profile;
    let (loss, output_gradient) = loss_backward(model, state, target)?;
    let mut diagnostic_signals = retain_diagnostics.then(ReverseDiagnosticSignals::new);
    if let Some(signals) = &mut diagnostic_signals {
        signals.per_sample_losses = super::graph_loss::diagnostic_per_sample_losses(state, target)?;
    }
    let mut pass = BackwardPass {
        state,
        activation_cache,
        gradients: BTreeMap::new(),
        diagnostic_signals,
    };
    let mut residual_gradient =
        pass.execute_output_and_final_normalization(model, &output_gradient)?;
    for block_number in (0..pass.state.blocks.len()).rev() {
        if let Some(signals) = &mut pass.diagnostic_signals {
            signals.layer_gradients.push(residual_gradient.clone());
        }
        residual_gradient = pass.execute_block(block_number, &residual_gradient)?;
    }
    let input_projection = matrix_backward(
        &view(&pass.state.compute_input)?,
        &view(
            pass.state
                .compute_parameters
                .get("input_projection.weight")?,
        )?,
        &view(&residual_gradient)?,
        profile,
    )?;
    let (input_gradient, weight_gradient) = input_projection.into_parts();
    add_gradient(
        &mut pass.gradients,
        "input_projection.weight",
        weight_gradient,
    )?;
    let gradient_registry = GradientRegistry::from_named(parameters, pass.gradients)?;
    if let Some(signals) = &mut pass.diagnostic_signals {
        signals.canonicalize();
    }
    Ok(GenericBackwardResult {
        loss,
        input_gradient,
        gradient_registry,
        diagnostic_signals: pass.diagnostic_signals,
    })
}

impl<Element: KernelStorage> BackwardPass<'_, Element> {
    fn execute_output_and_final_normalization(
        &mut self,
        model: ModelConfiguration,
        output_gradient: &Tensor<Element>,
    ) -> Result<Tensor<Element>, OperatorError> {
        let output_weight = self
            .state
            .compute_parameters
            .get("output_projection.weight")?;
        let output_input_gradient = if model.output_bias() {
            let result = dense_backward(
                &view(self.state.final_normalization.normalized())?,
                &view(output_weight)?,
                &view(output_gradient)?,
                invocation(self.state, self.activation_cache, "output_projection"),
                self.state.profile,
            )?;
            let (input_gradient, weight_gradient, bias_gradient) = result.into_parts();
            add_gradient(
                &mut self.gradients,
                "output_projection.weight",
                weight_gradient,
            )?;
            add_gradient(&mut self.gradients, "output_projection.bias", bias_gradient)?;
            input_gradient
        } else {
            let result = matrix_backward(
                &view(self.state.final_normalization.normalized())?,
                &view(output_weight)?,
                &view(output_gradient)?,
                self.state.profile,
            )?;
            let (input_gradient, weight_gradient) = result.into_parts();
            add_gradient(
                &mut self.gradients,
                "output_projection.weight",
                weight_gradient,
            )?;
            input_gradient
        };
        if let Some(signals) = &mut self.diagnostic_signals {
            signals.layer_gradients.push(output_input_gradient.clone());
        }
        let final_residual_stream = self.state.final_residual_stream()?;
        let final_scale = self
            .state
            .compute_parameters
            .get("final_normalization.normalization_scale")?;
        let normalization = rms_norm_backward(
            &view(final_residual_stream)?,
            &view(final_scale)?,
            &view(&output_input_gradient)?,
            &view(self.state.final_normalization.inverse_root_mean_square())?,
            invocation(self.state, self.activation_cache, "final_normalization"),
            self.state.profile,
        )?;
        let (input_gradient, scale_gradient) = normalization.into_parts();
        add_gradient(
            &mut self.gradients,
            "final_normalization.normalization_scale",
            scale_gradient,
        )?;
        Ok(input_gradient)
    }

    fn execute_block(
        &mut self,
        block_number: usize,
        residual_gradient: &Tensor<Element>,
    ) -> Result<Tensor<Element>, OperatorError> {
        let block = self
            .state
            .blocks
            .get(block_number)
            .ok_or(OperatorError::DimensionMismatch)?;
        if block.block_number != block_number {
            return Err(OperatorError::DimensionMismatch);
        }
        let prefix = format!("blocks.{block_number:08}.");
        let branches = self.reverse_down_and_activations(block, residual_gradient, &prefix)?;
        let projections = reverse_up_and_gate(self.state, block, &branches, &prefix)?;
        let residual_stream = self.state.residual_stream(block_number)?;
        let scale = self
            .state
            .compute_parameters
            .get(&format!("{prefix}normalization_scale"))?;
        let normalization_identity = format!("{prefix}normalization");
        let normalization = rms_norm_backward(
            &view(residual_stream)?,
            &view(scale)?,
            &view(&projections.normalized_gradient)?,
            &view(block.normalization.inverse_root_mean_square())?,
            invocation(self.state, self.activation_cache, &normalization_identity),
            self.state.profile,
        )?;
        let (normalization_input_gradient, scale_gradient) = normalization.into_parts();
        add_block_gradients(
            &mut self.gradients,
            &prefix,
            scale_gradient,
            projections,
            branches.down_weight_gradient,
        )?;
        residual_forward(
            &view(&branches.residual_bypass_gradient)?,
            &view(&normalization_input_gradient)?,
            self.state.profile,
        )
    }

    fn reverse_down_and_activations(
        &mut self,
        block: &BlockForwardState<Element>,
        residual_gradient: &Tensor<Element>,
        prefix: &str,
    ) -> Result<DownActivationGradients<Element>, OperatorError> {
        let residual = residual_backward(&view(residual_gradient)?, self.state.profile)?;
        let (residual_bypass_gradient, down_projection_gradient) = residual.into_parts();
        let down = matrix_backward(
            &view(&block.gated_activation)?,
            &view(
                self.state
                    .compute_parameters
                    .get(&format!("{prefix}down_projection.weight"))?,
            )?,
            &view(&down_projection_gradient)?,
            self.state.profile,
        )?;
        let (gated_activation_gradient, down_weight_gradient) = down.into_parts();
        if let Some(signals) = &mut self.diagnostic_signals {
            signals
                .neuron_gradients
                .push(gated_activation_gradient.clone());
        }
        let swiglu_identity = format!("{prefix}swiglu");
        let swiglu = swiglu_backward(
            &view(block.up_projection.result())?,
            &view(block.gate_projection.result())?,
            &view(&gated_activation_gradient)?,
            invocation(self.state, self.activation_cache, &swiglu_identity),
            self.state.profile,
        )?;
        let (up_projection_gradient, gate_projection_gradient) = swiglu.into_parts();
        Ok(DownActivationGradients {
            residual_bypass_gradient,
            up_projection_gradient,
            gate_projection_gradient,
            down_weight_gradient,
        })
    }
}

struct DownActivationGradients<Element: KernelStorage> {
    residual_bypass_gradient: Tensor<Element>,
    up_projection_gradient: Tensor<Element>,
    gate_projection_gradient: Tensor<Element>,
    down_weight_gradient: Tensor<f32>,
}

struct ProjectionGradients<Element: KernelStorage> {
    normalized_gradient: Tensor<Element>,
    up_weight_gradient: Tensor<f32>,
    gate_weight_gradient: Tensor<f32>,
}

fn reverse_up_and_gate<Element: KernelStorage>(
    state: &ForwardState<Element>,
    block: &BlockForwardState<Element>,
    branches: &DownActivationGradients<Element>,
    prefix: &str,
) -> Result<ProjectionGradients<Element>, OperatorError> {
    let normalized = block.normalization.normalized();
    let up = matrix_backward(
        &view(normalized)?,
        &view(
            state
                .compute_parameters
                .get(&format!("{prefix}up_projection.weight"))?,
        )?,
        &view(&branches.up_projection_gradient)?,
        state.profile,
    )?;
    let gate = matrix_backward(
        &view(normalized)?,
        &view(
            state
                .compute_parameters
                .get(&format!("{prefix}gate_projection.weight"))?,
        )?,
        &view(&branches.gate_projection_gradient)?,
        state.profile,
    )?;
    let (up_input_gradient, up_weight_gradient) = up.into_parts();
    let (gate_input_gradient, gate_weight_gradient) = gate.into_parts();
    let normalized_gradient = residual_forward(
        &view(&up_input_gradient)?,
        &view(&gate_input_gradient)?,
        state.profile,
    )?;
    Ok(ProjectionGradients {
        normalized_gradient,
        up_weight_gradient,
        gate_weight_gradient,
    })
}

fn add_block_gradients<Element: KernelStorage>(
    gradients: &mut BTreeMap<String, Tensor<f32>>,
    prefix: &str,
    scale_gradient: Tensor<f32>,
    projections: ProjectionGradients<Element>,
    down_weight_gradient: Tensor<f32>,
) -> Result<(), OperatorError> {
    add_gradient(
        gradients,
        &format!("{prefix}normalization_scale"),
        scale_gradient,
    )?;
    add_gradient(
        gradients,
        &format!("{prefix}up_projection.weight"),
        projections.up_weight_gradient,
    )?;
    add_gradient(
        gradients,
        &format!("{prefix}gate_projection.weight"),
        projections.gate_weight_gradient,
    )?;
    add_gradient(
        gradients,
        &format!("{prefix}down_projection.weight"),
        down_weight_gradient,
    )?;
    Ok(())
}

fn add_gradient(
    gradients: &mut BTreeMap<String, Tensor<f32>>,
    canonical_name: &str,
    gradient: Tensor<f32>,
) -> Result<(), OperatorError> {
    if gradients
        .insert(canonical_name.to_owned(), gradient)
        .is_some()
    {
        Err(OperatorError::DimensionMismatch)
    } else {
        Ok(())
    }
}

fn invocation<'cache, Element: KernelStorage>(
    state: &'cache ForwardState<Element>,
    activation_cache: &'cache mut ActivationCache,
    invocation_identity: &'cache str,
) -> ActivationCacheInvocation<'cache, ActivationCache> {
    ActivationCacheInvocation::new(
        activation_cache,
        &state.parameter_generation_id,
        &state.batch_identity,
        invocation_identity,
    )
}
