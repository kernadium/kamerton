//! Exact ascending GRAPH-001 forward orchestration.

use crate::configuration::{ModelConfiguration, WorkloadConfiguration};
use crate::data_type::{Tensor, TensorView};
use crate::kernels::{
    DenseForwardResult, EducationalExecutionProfile, KernelStorage, MatrixMultiplicationResult,
    OperatorError, residual_forward,
};

use super::super::{ActivationCache, ParameterRegistry};
use super::graph_forward_binding::ForwardBinding;
use super::graph_state::{
    BlockForwardState, ComputeParameterRegistry, ForwardState, OutputProjection,
};

pub(in crate::engine) fn execute<Element: KernelStorage>(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    parameters: &ParameterRegistry,
    input: &TensorView<'_, f32>,
    batch_identity: &str,
    profile: EducationalExecutionProfile,
    activation_cache: &mut ActivationCache,
) -> Result<ForwardState<Element>, OperatorError> {
    if Element::EXECUTION_PROFILE != profile {
        return Err(OperatorError::UnsupportedViewOrDType);
    }
    let compute_input = convert_source::<Element>(model, workload, input)?;
    let compute_parameters = ComputeParameterRegistry::materialize(parameters)?;
    let generation_id = parameters.generation_id().to_owned();
    let mut binding = ForwardBinding {
        generation_id: &generation_id,
        batch_identity,
        profile,
        activation_cache: Some(activation_cache),
        completed_projections: 0,
    };
    let input_projection = binding.project(
        &compute_input,
        compute_parameters.get("input_projection.weight")?,
    )?;
    let blocks = execute_blocks(model, &compute_parameters, &input_projection, &mut binding)?;
    let final_residual_stream = blocks
        .last()
        .map(|block| &block.next_residual_stream)
        .ok_or(OperatorError::DimensionMismatch)?;
    let final_scale = compute_parameters.get("final_normalization.normalization_scale")?;
    let final_normalization = binding.normalize(
        &view(final_residual_stream)?,
        &view(final_scale)?,
        model.rms_epsilon(),
        "final_normalization",
    )?;
    let output_projection = execute_output(
        model,
        &compute_parameters,
        final_normalization.normalized(),
        &mut binding,
    )?;
    Ok(ForwardState {
        workload,
        parameter_generation_id: generation_id,
        batch_identity: batch_identity.to_owned(),
        profile,
        compute_parameters,
        compute_input,
        input_projection,
        blocks: blocks.into_boxed_slice(),
        final_normalization,
        output_projection,
    })
}

pub(in crate::engine) fn predict<Element: KernelStorage>(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    parameters: &ParameterRegistry,
    input: &TensorView<'_, f32>,
    profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    if Element::EXECUTION_PROFILE != profile {
        return Err(OperatorError::UnsupportedViewOrDType);
    }
    let compute_parameters = ComputeParameterRegistry::materialize(parameters)?;
    let input = convert_source::<Element>(model, workload, input)?;
    predict_prepared(model, workload, &compute_parameters, &input, profile)
        .map(|(output, _)| output)
}

pub(in crate::engine) fn predict_prepared<Element: KernelStorage>(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    compute_parameters: &ComputeParameterRegistry<Element>,
    input: &Tensor<Element>,
    profile: EducationalExecutionProfile,
) -> Result<(Tensor<Element>, u64), OperatorError> {
    if Element::EXECUTION_PROFILE != profile
        || input.shape().dimensions() != [workload.batch_size() as u64, model.input_width() as u64]
    {
        return Err(OperatorError::UnsupportedViewOrDType);
    }
    let mut binding = ForwardBinding {
        generation_id: "",
        batch_identity: "",
        profile,
        activation_cache: None,
        completed_projections: 0,
    };
    let mut residual = binding
        .project(input, compute_parameters.get("input_projection.weight")?)?
        .into_result();
    for block_number in 0..native_block_count(model)? {
        // Only the next residual survives this block. No cache records or complete forward state
        // are created, and all backward-only block values drop before the following block.
        residual = execute_block(
            model,
            compute_parameters,
            &residual,
            block_number,
            &mut binding,
        )?
        .next_residual_stream;
    }
    let normalized = binding.normalize(
        &view(&residual)?,
        &view(compute_parameters.get("final_normalization.normalization_scale")?)?,
        model.rms_epsilon(),
        "final_normalization",
    )?;
    let output = execute_output(
        model,
        compute_parameters,
        normalized.normalized(),
        &mut binding,
    )?
    .into_result();
    Ok((output, binding.completed_projections))
}

fn execute_blocks<Element: KernelStorage>(
    model: ModelConfiguration,
    parameters: &ComputeParameterRegistry<Element>,
    input_projection: &MatrixMultiplicationResult<Element>,
    binding: &mut ForwardBinding<'_>,
) -> Result<Vec<BlockForwardState<Element>>, OperatorError> {
    let block_count = native_block_count(model)?;
    let mut blocks: Vec<BlockForwardState<Element>> = Vec::new();
    blocks
        .try_reserve_exact(block_count)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    for block_number in 0..block_count {
        let residual_stream = if block_number == 0 {
            input_projection.result()
        } else {
            &blocks
                .get(block_number - 1)
                .ok_or(OperatorError::DimensionMismatch)?
                .next_residual_stream
        };
        blocks.push(execute_block(
            model,
            parameters,
            residual_stream,
            block_number,
            binding,
        )?);
    }
    Ok(blocks)
}

fn execute_block<Element: KernelStorage>(
    model: ModelConfiguration,
    parameters: &ComputeParameterRegistry<Element>,
    residual_stream: &Tensor<Element>,
    block_number: usize,
    binding: &mut ForwardBinding<'_>,
) -> Result<BlockForwardState<Element>, OperatorError> {
    let profile = binding.profile;
    let prefix = format!("blocks.{block_number:08}.");
    let scale = parameters.get(&format!("{prefix}normalization_scale"))?;
    let normalization_identity = format!("{prefix}normalization");
    let normalization = binding.normalize(
        &view(residual_stream)?,
        &view(scale)?,
        model.rms_epsilon(),
        &normalization_identity,
    )?;
    // GRAPH-001: normalized = RMSNorm(residual); gated = up(normalized)*
    // (gate(normalized)*sigmoid(gate(normalized))); residual' = residual + down(gated).
    // The named calls below keep the prescribed normalization, projection and store order.
    let up_projection = binding.project(
        normalization.normalized(),
        parameters.get(&format!("{prefix}up_projection.weight"))?,
    )?;
    let gate_projection = binding.project(
        normalization.normalized(),
        parameters.get(&format!("{prefix}gate_projection.weight"))?,
    )?;
    let swiglu_identity = format!("{prefix}swiglu");
    let gated_activation = binding.swiglu(
        &view(up_projection.result())?,
        &view(gate_projection.result())?,
        &swiglu_identity,
    )?;
    let block_delta = binding.project(
        &gated_activation,
        parameters.get(&format!("{prefix}down_projection.weight"))?,
    )?;
    let next_residual_stream = residual_forward(
        &view(residual_stream)?,
        &view(block_delta.result())?,
        profile,
    )?;
    Ok(BlockForwardState {
        block_number,
        normalization,
        up_projection,
        gate_projection,
        gated_activation,
        next_residual_stream,
    })
}

fn execute_output<Element: KernelStorage>(
    model: ModelConfiguration,
    parameters: &ComputeParameterRegistry<Element>,
    normalized: &Tensor<Element>,
    binding: &mut ForwardBinding<'_>,
) -> Result<OutputProjection<Element>, OperatorError> {
    let weight = parameters.get("output_projection.weight")?;
    if !model.output_bias() {
        return binding
            .project(normalized, weight)
            .map(OutputProjection::Matrix);
    }
    let bias = parameters.get("output_projection.bias")?;
    let result: DenseForwardResult<Element> =
        binding.dense(&view(normalized)?, &view(weight)?, &view(bias)?)?;
    Ok(OutputProjection::Dense(result))
}

pub(in crate::engine) fn convert_source<Element: KernelStorage>(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    input: &TensorView<'_, f32>,
) -> Result<Tensor<Element>, OperatorError> {
    let expected = [workload.batch_size() as u64, model.input_width() as u64];
    let [batch_size, input_width] = input.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    if [*batch_size, *input_width] != expected {
        return Err(OperatorError::DimensionMismatch);
    }
    let count = usize::try_from(input.shape().element_count())
        .map_err(|_| OperatorError::ExtentOverflow)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    for row in 0..*batch_size {
        for column in 0..*input_width {
            let source = input
                .value_at(&[row, column])
                .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
            values.push(Element::store(*source).map_err(|_| OperatorError::NonFiniteValue)?);
        }
    }
    let input =
        Tensor::new(values, input.shape().clone()).map_err(|_| OperatorError::ExtentOverflow)?;
    #[cfg(test)]
    INPUT_PREPARATIONS.with(|value| value.set(value.get() + 1));
    Ok(input)
}

#[cfg(test)]
thread_local! {
    static INPUT_PREPARATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in crate::engine) fn input_preparation_count() -> u64 {
    INPUT_PREPARATIONS.with(std::cell::Cell::get)
}

fn native_block_count(model: ModelConfiguration) -> Result<usize, OperatorError> {
    usize::try_from(model.block_count()).map_err(|_| OperatorError::ExtentOverflow)
}

pub(in crate::engine) fn view<Element: crate::data_type::TensorElement>(
    tensor: &Tensor<Element>,
) -> Result<TensorView<'_, Element>, OperatorError> {
    tensor
        .view()
        .map_err(|_| OperatorError::UnsupportedViewOrDType)
}
