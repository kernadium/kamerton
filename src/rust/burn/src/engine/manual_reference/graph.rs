//! Scalar forward values and analytic loss seeds, never Burn/autodiff operator results.

use std::{error::Error, io};

use super::super::InitializedBurnEngine;
use super::block::{read_parameter_matrix, read_parameter_vector};
use super::scalar::{self, Rms, Stores};

pub(super) struct Dimensions {
    pub(super) rows: usize,
    pub(super) input: usize,
    pub(super) model: usize,
    pub(super) intermediate: usize,
    pub(super) output: usize,
}

pub(super) struct Block {
    pub(super) normalization: Rms,
    pub(super) up_weight: Vec<f32>,
    pub(super) gate_weight: Vec<f32>,
    pub(super) down_weight: Vec<f32>,
    pub(super) up: Vec<f32>,
    pub(super) gate: Vec<f32>,
    pub(super) gated: Vec<f32>,
}

pub(super) struct Forward {
    pub(super) dimensions: Dimensions,
    pub(super) stores: Stores,
    pub(super) input: Vec<f32>,
    pub(super) input_weight: Vec<f32>,
    pub(super) blocks: Vec<Block>,
    pub(super) final_normalization: Rms,
    pub(super) output_weight: Vec<f32>,
    pub(super) prediction: Vec<f32>,
    pub(super) prediction_gradient: Vec<f32>,
}

pub(super) enum Target<'target> {
    Mse(&'target [f32]),
    CrossEntropy(&'target [u32]),
}

pub(super) fn evaluate(
    engine: &InitializedBurnEngine,
    input: &[f32],
    target: Target<'_>,
) -> Result<Forward, Box<dyn Error>> {
    let model = engine.model_configuration();
    let dimensions = Dimensions {
        rows: usize::try_from(engine.require_workload()?.batch_size())?,
        input: usize::try_from(model.input_width())?,
        model: usize::try_from(model.model_width())?,
        intermediate: usize::try_from(model.intermediate_width())?,
        output: usize::try_from(model.output_width())?,
    };
    let dtype = engine.execution_configuration().compute_data_type();
    if !matches!(
        dtype,
        kamerton_configuration::NumericDataType::Float32
            | kamerton_configuration::NumericDataType::Bfloat16
    ) || input.len() != dimensions.rows * dimensions.input
    {
        return Err(io::Error::other("manual graph input/selected dtype mismatch").into());
    }
    let stores = Stores(dtype);
    let input = stores.values(input);
    let input_weight = matrix(engine, "input_projection.weight", stores)?;
    let mut residual = stores.values(&scalar::projection(
        &input,
        &input_weight,
        dimensions.rows,
        dimensions.input,
        dimensions.model,
    ));
    let epsilon = model.rms_epsilon() as f32;
    let mut blocks = Vec::new();
    for number in 0..model.block_count() {
        let block = block(engine, number, &residual, &dimensions, epsilon, stores)?;
        let down = stores.values(&scalar::projection(
            &block.gated,
            &block.down_weight,
            dimensions.rows,
            dimensions.intermediate,
            dimensions.model,
        ));
        residual = scalar::add(&residual, &down, stores);
        blocks.push(block);
    }
    let scale = vector(engine, "final_normalization.normalization_scale", stores)?;
    let final_normalization = scalar::rms(&residual, &scale, epsilon, stores);
    let output_weight = matrix(engine, "output_projection.weight", stores)?;
    let mut prediction = scalar::projection(
        &final_normalization.output,
        &output_weight,
        dimensions.rows,
        dimensions.model,
        dimensions.output,
    );
    if model.output_bias() {
        let bias = vector(engine, "output_projection.bias", stores)?;
        for (index, value) in prediction.iter_mut().enumerate() {
            *value += bias[index % dimensions.output];
        }
    }
    // The unbiased projection or the complete biased affine head stores once here.
    let prediction = stores.values(&prediction);
    let prediction_gradient = loss_gradient(&prediction, &target, &dimensions, stores)?;
    Ok(Forward {
        dimensions,
        stores,
        input,
        input_weight,
        blocks,
        final_normalization,
        output_weight,
        prediction,
        prediction_gradient,
    })
}

fn block(
    engine: &InitializedBurnEngine,
    number: i32,
    residual: &[f32],
    dimensions: &Dimensions,
    epsilon: f32,
    stores: Stores,
) -> Result<Block, Box<dyn Error>> {
    let prefix = format!("blocks.{number:08}.");
    let scale = vector(engine, &format!("{prefix}normalization_scale"), stores)?;
    let normalization = scalar::rms(residual, &scale, epsilon, stores);
    let up_weight = matrix(engine, &format!("{prefix}up_projection.weight"), stores)?;
    let gate_weight = matrix(engine, &format!("{prefix}gate_projection.weight"), stores)?;
    let down_weight = matrix(engine, &format!("{prefix}down_projection.weight"), stores)?;
    let project = |weight: &[f32]| {
        stores.values(&scalar::projection(
            &normalization.output,
            weight,
            dimensions.rows,
            dimensions.model,
            dimensions.intermediate,
        ))
    };
    let up = project(&up_weight);
    let gate = project(&gate_weight);
    let gated = up
        .iter()
        .zip(&gate)
        .map(|(up, gate)| {
            // SiLU is internal wide algebra, not an additional stored graph value.
            stores.activation(up * (gate * scalar::sigmoid(*gate)))
        })
        .collect();
    Ok(Block {
        normalization,
        up_weight,
        gate_weight,
        down_weight,
        up,
        gate,
        gated,
    })
}

fn loss_gradient(
    prediction: &[f32],
    target: &Target<'_>,
    dimensions: &Dimensions,
    stores: Stores,
) -> Result<Vec<f32>, Box<dyn Error>> {
    match target {
        Target::Mse(target) if target.len() == prediction.len() => Ok(prediction
            .iter()
            .zip(*target)
            .map(|(prediction, target)| {
                stores.activation(
                    2.0 * (prediction - stores.activation(*target))
                        / (dimensions.rows * dimensions.output) as f32,
                )
            })
            .collect()),
        Target::CrossEntropy(classes) if classes.len() == dimensions.rows => {
            cross_entropy_gradient(prediction, classes, dimensions, stores)
        }
        _ => Err(io::Error::other("manual graph target extent mismatch").into()),
    }
}

fn cross_entropy_gradient(
    prediction: &[f32],
    classes: &[u32],
    dimensions: &Dimensions,
    stores: Stores,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut result = Vec::with_capacity(prediction.len());
    for (row, selected) in prediction.chunks_exact(dimensions.output).zip(classes) {
        let selected = usize::try_from(*selected)?;
        if selected >= dimensions.output {
            return Err(io::Error::other("manual CE class is out of range").into());
        }
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exponential: Vec<_> = row.iter().map(|value| (value - maximum).exp()).collect();
        let sum: f32 = exponential.iter().sum();
        for (column, exponential) in exponential.into_iter().enumerate() {
            let indicator = if column == selected { 1.0 } else { 0.0 };
            result
                .push(stores.activation((exponential / sum - indicator) / dimensions.rows as f32));
        }
    }
    Ok(result)
}

fn matrix(
    engine: &InitializedBurnEngine,
    name: &str,
    stores: Stores,
) -> Result<Vec<f32>, Box<dyn Error>> {
    Ok(stores.values(&read_parameter_matrix(engine, name)?))
}

fn vector(
    engine: &InitializedBurnEngine,
    name: &str,
    stores: Stores,
) -> Result<Vec<f32>, Box<dyn Error>> {
    Ok(stores.values(&read_parameter_vector(engine, name)?))
}
