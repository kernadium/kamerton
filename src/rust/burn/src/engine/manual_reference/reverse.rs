//! Independent analytic reverse of the scalar logical operators.

use std::{collections::BTreeMap, error::Error};

use super::super::InitializedBurnEngine;
use super::graph::{Block, Dimensions, Forward};
use super::scalar::{self, Stores};
use super::{
    CompleteBackwardReference, ParameterGradientReference, canonical_order, insert_exact,
    insert_weight,
};

pub(super) fn evaluate(
    engine: &InitializedBurnEngine,
    forward: Forward,
) -> Result<CompleteBackwardReference, Box<dyn Error>> {
    let dimensions = &forward.dimensions;
    let stores = forward.stores;
    let mut gradients = BTreeMap::new();
    insert_weight(
        &mut gradients,
        "output_projection.weight",
        scalar::weight_gradient(
            &forward.final_normalization.output,
            &forward.prediction_gradient,
            dimensions.rows,
            dimensions.model,
            dimensions.output,
        ),
    )?;
    if engine.model_configuration().output_bias() {
        let mut gradient = vec![0.0; dimensions.output];
        for row in forward.prediction_gradient.chunks_exact(dimensions.output) {
            for (sum, value) in gradient.iter_mut().zip(row) {
                *sum += value;
            }
        }
        // Bias is a master parameter: no compute-store round of its row-reduced gradient.
        insert_exact(&mut gradients, "output_projection.bias", gradient)?;
    }
    let normalized_gradient = scalar::input_gradient(
        &forward.prediction_gradient,
        &forward.output_weight,
        dimensions.rows,
        dimensions.model,
        dimensions.output,
        stores,
    );
    let (mut residual_gradient, scale_gradient) =
        scalar::rms_backward(&forward.final_normalization, &normalized_gradient, stores);
    insert_exact(
        &mut gradients,
        "final_normalization.normalization_scale",
        scale_gradient,
    )?;
    for (number, block) in forward.blocks.iter().enumerate().rev() {
        residual_gradient = block_reverse(
            &mut gradients,
            number,
            block,
            &residual_gradient,
            dimensions,
            stores,
        )?;
    }
    insert_weight(
        &mut gradients,
        "input_projection.weight",
        scalar::weight_gradient(
            &forward.input,
            &residual_gradient,
            dimensions.rows,
            dimensions.input,
            dimensions.model,
        ),
    )?;
    let input_gradient = scalar::input_gradient(
        &residual_gradient,
        &forward.input_weight,
        dimensions.rows,
        dimensions.input,
        dimensions.model,
        stores,
    );
    Ok(CompleteBackwardReference {
        prediction: forward.prediction,
        input_gradient,
        parameter_gradients: canonical_order(engine, gradients)?,
    })
}

fn block_reverse(
    gradients: &mut BTreeMap<String, ParameterGradientReference>,
    number: usize,
    block: &Block,
    result_gradient: &[f32],
    dimensions: &Dimensions,
    stores: Stores,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let prefix = format!("blocks.{number:08}.");
    insert_weight(
        gradients,
        &format!("{prefix}down_projection.weight"),
        scalar::weight_gradient(
            &block.gated,
            result_gradient,
            dimensions.rows,
            dimensions.intermediate,
            dimensions.model,
        ),
    )?;
    let gated_gradient = scalar::input_gradient(
        result_gradient,
        &block.down_weight,
        dimensions.rows,
        dimensions.intermediate,
        dimensions.model,
        stores,
    );
    let (up_gradient, gate_gradient) = swiglu_reverse(block, &gated_gradient, stores);
    insert_weight(
        gradients,
        &format!("{prefix}up_projection.weight"),
        scalar::weight_gradient(
            &block.normalization.output,
            &up_gradient,
            dimensions.rows,
            dimensions.model,
            dimensions.intermediate,
        ),
    )?;
    insert_weight(
        gradients,
        &format!("{prefix}gate_projection.weight"),
        scalar::weight_gradient(
            &block.normalization.output,
            &gate_gradient,
            dimensions.rows,
            dimensions.model,
            dimensions.intermediate,
        ),
    )?;
    let up_input = scalar::input_gradient(
        &up_gradient,
        &block.up_weight,
        dimensions.rows,
        dimensions.model,
        dimensions.intermediate,
        stores,
    );
    let gate_input = scalar::input_gradient(
        &gate_gradient,
        &block.gate_weight,
        dimensions.rows,
        dimensions.model,
        dimensions.intermediate,
        stores,
    );
    let normalized_gradient = scalar::add(&up_input, &gate_input, stores);
    let (residual_gradient, scale_gradient) =
        scalar::rms_backward(&block.normalization, &normalized_gradient, stores);
    insert_exact(
        gradients,
        &format!("{prefix}normalization_scale"),
        scale_gradient,
    )?;
    Ok(scalar::add(result_gradient, &residual_gradient, stores))
}

fn swiglu_reverse(block: &Block, gradient: &[f32], stores: Stores) -> (Vec<f32>, Vec<f32>) {
    let mut up_gradient = Vec::with_capacity(gradient.len());
    let mut gate_gradient = Vec::with_capacity(gradient.len());
    for ((gradient, up), gate) in gradient.iter().zip(&block.up).zip(&block.gate) {
        let sigmoid = scalar::sigmoid(*gate);
        up_gradient.push(stores.activation(gradient * (gate * sigmoid)));
        gate_gradient.push(
            stores.activation((gradient * up) * (sigmoid + (gate * sigmoid) * (1.0 - sigmoid))),
        );
    }
    (up_gradient, gate_gradient)
}
