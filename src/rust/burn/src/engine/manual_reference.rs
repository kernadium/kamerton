//! Independent scalar complete-graph reference for both stores, heads, losses and arbitrary shapes.

use std::{collections::BTreeMap, error::Error, io};

pub(in crate::engine) mod assertions;
pub(in crate::engine) mod block;
mod graph;
mod reverse;
mod scalar;

use super::{BurnParameterRegistryEntry, InitializedBurnEngine};
use block::WeightGradient;

pub(super) struct CompleteBackwardReference {
    pub(super) prediction: Vec<f32>,
    pub(super) input_gradient: Vec<f32>,
    pub(super) parameter_gradients: Vec<ParameterGradientReference>,
}

pub(super) struct ParameterGradientReference {
    pub(super) canonical_name: String,
    pub(super) values: Vec<f32>,
    pub(super) absolute_term_sums: Option<Vec<f32>>,
}

pub(super) fn evaluate_mse(
    engine: &InitializedBurnEngine,
    input: &[f32],
    target: &[f32],
) -> Result<CompleteBackwardReference, Box<dyn Error>> {
    reverse::evaluate(
        engine,
        graph::evaluate(engine, input, graph::Target::Mse(target))?,
    )
}

pub(super) fn evaluate_softmax_cross_entropy(
    engine: &InitializedBurnEngine,
    input: &[f32],
    class_index: &[u32],
) -> Result<CompleteBackwardReference, Box<dyn Error>> {
    reverse::evaluate(
        engine,
        graph::evaluate(engine, input, graph::Target::CrossEntropy(class_index))?,
    )
}

fn canonical_order(
    engine: &InitializedBurnEngine,
    mut gradients: BTreeMap<String, ParameterGradientReference>,
) -> Result<Vec<ParameterGradientReference>, Box<dyn Error>> {
    let mut result = Vec::new();
    result.try_reserve_exact(engine.parameter_registry().len())?;
    for parameter in engine.parameter_registry().entries() {
        result.push(remove_gradient(parameter, &mut gradients)?);
    }
    if gradients.is_empty() {
        Ok(result)
    } else {
        Err(io::Error::other("manual backward retained an unknown parameter gradient").into())
    }
}

fn remove_gradient(
    parameter: &BurnParameterRegistryEntry,
    gradients: &mut BTreeMap<String, ParameterGradientReference>,
) -> Result<ParameterGradientReference, Box<dyn Error>> {
    gradients
        .remove(parameter.canonical_name())
        .ok_or_else(|| {
            io::Error::other(format!(
                "manual backward omitted {}",
                parameter.canonical_name()
            ))
        })
        .map_err(Into::into)
}

fn insert_exact(
    gradients: &mut BTreeMap<String, ParameterGradientReference>,
    canonical_name: &str,
    values: Vec<f32>,
) -> Result<(), Box<dyn Error>> {
    insert(
        gradients,
        ParameterGradientReference {
            canonical_name: canonical_name.to_owned(),
            values,
            absolute_term_sums: None,
        },
    )
}

fn insert_weight(
    gradients: &mut BTreeMap<String, ParameterGradientReference>,
    canonical_name: &str,
    gradient: WeightGradient,
) -> Result<(), Box<dyn Error>> {
    insert(
        gradients,
        ParameterGradientReference {
            canonical_name: canonical_name.to_owned(),
            values: gradient.values,
            absolute_term_sums: Some(gradient.absolute_term_sums),
        },
    )
}

fn insert(
    gradients: &mut BTreeMap<String, ParameterGradientReference>,
    gradient: ParameterGradientReference,
) -> Result<(), Box<dyn Error>> {
    if gradients
        .insert(gradient.canonical_name.clone(), gradient)
        .is_some()
    {
        Err(io::Error::other("manual backward produced a duplicate gradient").into())
    } else {
        Ok(())
    }
}
