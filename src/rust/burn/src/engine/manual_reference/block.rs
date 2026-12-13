//! Parameter boundary readers and scalar gradient results shared by independent tests.

use super::super::InitializedBurnEngine;
use std::{error::Error, io};

pub(in crate::engine) struct WeightGradient {
    pub(in crate::engine) values: Vec<f32>,
    pub(in crate::engine) absolute_term_sums: Vec<f32>,
}

#[cfg(feature = "rocm")]
mod segment;
#[cfg(feature = "rocm")]
pub(in crate::engine) use segment::evaluate;

pub(in crate::engine) fn read_parameter_matrix(
    engine: &InitializedBurnEngine,
    canonical_name: &str,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let entry = engine
        .parameter_registry()
        .get(canonical_name)
        .ok_or_else(|| io::Error::other(format!("missing parameter {canonical_name}")))?;
    let tensor = entry
        .rank_two_tensor()
        .ok_or_else(|| io::Error::other(format!("parameter {canonical_name} is not rank two")))?;
    Ok(tensor
        .clone()
        .without_autodiff()
        .into_data()
        .as_slice::<f32>()?
        .to_vec())
}

pub(in crate::engine) fn read_parameter_vector(
    engine: &InitializedBurnEngine,
    canonical_name: &str,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let entry = engine
        .parameter_registry()
        .get(canonical_name)
        .ok_or_else(|| io::Error::other(format!("missing parameter {canonical_name}")))?;
    let tensor = entry
        .rank_one_tensor()
        .ok_or_else(|| io::Error::other(format!("parameter {canonical_name} is not rank one")))?;
    Ok(tensor
        .clone()
        .without_autodiff()
        .into_data()
        .as_slice::<f32>()?
        .to_vec())
}
