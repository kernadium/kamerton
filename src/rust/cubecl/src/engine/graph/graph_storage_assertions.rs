//! Test-only independent storage conversion, physical readback and exact stored-word assertions.

use std::error::Error;

use cubecl::CubeElement;
use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;
use half::bf16;
use kamerton_contracts::v1::TensorShape;

use super::forward_state::ResidentTensor;
use super::graph_storage::GraphStorageDataType;
use crate::CubeClGraphStage;

pub(super) fn stored_value(storage: GraphStorageDataType, value: f32) -> f32 {
    match storage {
        GraphStorageDataType::Binary32 => value,
        GraphStorageDataType::BFloat16 => f32::from(bf16::from_f32(value)),
    }
}

pub(super) fn read_values(
    client: &Client,
    tensor: &ResidentTensor,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = client.read_one(tensor.tensor().handle.clone())?;
    Ok(match tensor.storage_data_type() {
        GraphStorageDataType::Binary32 => f32::from_bytes(&bytes).to_vec(),
        GraphStorageDataType::BFloat16 => bf16::from_bytes(&bytes)
            .iter()
            .map(|value| f32::from(*value))
            .collect(),
    })
}

pub(super) fn require_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
}

pub(super) fn upload_bfloat16_scalar(
    client: &Client,
    value: f32,
) -> Result<ResidentTensor, Box<dyn Error>> {
    let storage = GraphStorageDataType::BFloat16;
    let tensor = storage.upload(client, &[1, 1], &[value], CubeClGraphStage::UpProjection)?;
    Ok(ResidentTensor::new(
        TensorShape::new(&[1, 1])?,
        tensor,
        storage,
    ))
}

pub(super) fn read_bfloat16(
    client: &Client,
    tensor: &TensorHandle,
) -> Result<Vec<bf16>, Box<dyn Error>> {
    let bytes = client.read_one(tensor.handle.clone())?;
    Ok(bf16::from_bytes(&bytes).to_vec())
}

pub(super) fn run_fixed_rms_matrix(
    client: &Client,
    run_case: impl Fn(&Client, GraphStorageDataType, usize, usize) -> Result<(), Box<dyn Error>>,
    run_failure: impl Fn(&Client, GraphStorageDataType) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    for storage in [
        GraphStorageDataType::Binary32,
        GraphStorageDataType::BFloat16,
    ] {
        for [batch, width] in [[1, 1], [3, 36], [3, 37], [17, 512], [17, 513]] {
            run_case(client, storage, batch, width)?;
        }
        run_failure(client, storage)?;
    }
    Ok(())
}
