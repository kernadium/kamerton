//! Host readback assertions for resident optimizer-step tests.

use super::InitializedCubeClEngine;
use crate::{CubeClOptimizerState, optimizer::OptimizerMomentState};
use cubecl::prelude::*;
use std::error::Error;

pub(super) fn read_parameter(
    engine: &InitializedCubeClEngine,
    registry: &super::CubeClParameterRegistry,
    index: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let tensor = registry
        .entries()
        .get(index)
        .ok_or("parameter index")?
        .tensor();
    read_f32(engine, tensor)
}

pub(super) fn read_all_parameters(
    engine: &InitializedCubeClEngine,
    registry: &super::CubeClParameterRegistry,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut values = Vec::new();
    for entry in registry.entries() {
        values.extend(read_f32(engine, entry.tensor())?);
    }
    Ok(values)
}

pub(super) fn read_binary32(
    engine: &InitializedCubeClEngine,
    moment: &OptimizerMomentState<crate::CubeClOptimizerAllocation>,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let tensor = moment.binary32().ok_or("binary32 moment")?;
    read_f32(engine, tensor.allocation().tensor())
}

pub(super) fn read_update_count(
    engine: &InitializedCubeClEngine,
    state: &CubeClOptimizerState,
) -> Result<u64, Box<dyn Error>> {
    let tensor = state.cohort_ages().update_count().allocation().tensor();
    let bytes = engine.client().read_one(tensor.handle.clone())?;
    Ok(*u64::from_bytes(&bytes).first().ok_or("update count")?)
}

pub(super) fn read_u8(
    engine: &InitializedCubeClEngine,
    tensor: &cubecl::std::tensor::TensorHandle,
) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(engine.client().read_one(tensor.handle.clone())?.to_vec())
}

pub(super) fn read_f32(
    engine: &InitializedCubeClEngine,
    tensor: &cubecl::std::tensor::TensorHandle,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = engine.client().read_one(tensor.handle.clone())?;
    Ok(f32::from_bytes(&bytes).to_vec())
}
