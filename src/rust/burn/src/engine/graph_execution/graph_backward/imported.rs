//! Explicit snapshot boundary: complete host admission, then resident fp32 gradient upload.

use super::super::{
    BurnEngineStateError, BurnParameterInitializationError, InitializedBurnEngine, RankedTensor,
    registry::HostParameter, state::admit_parameters,
};
use super::{BurnGradientRegistry, BurnGradientRegistryEntry};
use burn::tensor::{DType, Device, Tensor, TensorData};
use kamerton_configuration::ParameterShapePlan;

#[cfg(test)]
#[path = "imported/when_gradients_are_imported_tests.rs"]
mod when_gradients_are_imported_tests;

/// Authenticates and uploads a canonical binary32 parameter-gradient TensorPack bound to `engine`.
///
/// # Errors
///
/// Returns a typed digest, canonical-format, inventory, finite-value, or allocation refusal.
pub fn import_gradients(
    engine: &InitializedBurnEngine,
    bytes: &[u8],
    sha256: &str,
    batch_identity: &str,
) -> Result<BurnGradientRegistry, BurnEngineStateError> {
    let plan = ParameterShapePlan::new(&engine.model_configuration());
    // The canonical fp32 gradient and master inventories are identical. Reuse their existing
    // authenticated decoder, including complete finite-value validation before any upload.
    let admitted = admit_parameters(&plan, bytes, sha256)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(admitted.len())
        .map_err(|_| BurnParameterInitializationError::AllocationFailed)?;
    let device = engine.device().clone().inner();
    for entry in admitted {
        entries.push(upload(entry, &device)?);
    }
    Ok(BurnGradientRegistry {
        loss_finite: None,
        entries: entries.into_boxed_slice(),
        configuration_sha256: engine.configuration_sha256().into(),
        batch_identity: batch_identity.into(),
        source_parameter_generation_id: engine.parameter_generation_id().clone(),
    })
}

fn upload(
    entry: HostParameter,
    device: &Device,
) -> Result<BurnGradientRegistryEntry, BurnEngineStateError> {
    let (descriptor, values) = entry.into_parts();
    let dimensions: Vec<usize> = descriptor
        .shape()
        .dimensions()
        .iter()
        .copied()
        .map(usize::try_from)
        .collect::<Result<_, _>>()
        .map_err(|_| BurnEngineStateError::ResourceBudgetOverflow)?;
    let data = TensorData::new(values.to_vec(), dimensions.clone());
    let tensor = match dimensions.as_slice() {
        [_] => {
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            RankedTensor::RankOne(Tensor::from_data(data, (device, DType::F32)))
        }
        [_, _] => {
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            RankedTensor::RankTwo(Tensor::from_data(data, (device, DType::F32)))
        }
        _ => return Err(BurnEngineStateError::ParameterInventoryMismatch),
    };
    Ok(BurnGradientRegistryEntry {
        canonical_name: descriptor.canonical_name().into(),
        shape: descriptor.shape().clone(),
        values,
        tensor,
    })
}
