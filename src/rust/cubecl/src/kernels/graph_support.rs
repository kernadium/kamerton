//! CubeCL upload, allocation, synchronization, resident validation, and readback helpers.

#[path = "graph_support/reduction.rs"]
pub(crate) mod reduction;
#[path = "graph_support/status.rs"]
mod status;

pub(crate) use status::PassStatus;
#[cfg(test)]
pub(crate) use status::take_status_reads;

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::host_boundary::first_nonfinite;
use crate::launch_geometry::{GeometryError, LaunchGeometry};
use crate::{CubeClGraphError, CubeClGraphStage};

/// One one-dimensional launch geometry for a graph-probe stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GraphDispatchGeometry {
    geometry: LaunchGeometry,
}

impl GraphDispatchGeometry {
    pub(crate) fn for_stage(
        client: &Client,
        stage: CubeClGraphStage,
        element_count: usize,
    ) -> Result<Self, CubeClGraphError> {
        let geometry =
            LaunchGeometry::query(client, element_count as u64).map_err(|error| match error {
                GeometryError::InvalidRuntimeLimits => CubeClGraphError::Runtime {
                    operation: "graph launch geometry query",
                    detail: "selected client reports a zero one-dimensional launch limit"
                        .to_owned(),
                },
                GeometryError::ExtentUnrepresentable => CubeClGraphError::DispatchGridOutOfRange {
                    stage,
                    element_count,
                },
            })?;
        Ok(Self { geometry })
    }

    pub(crate) const fn cube_count(self) -> CubeCount {
        CubeCount::Static(self.geometry.cube_count(), 1, 1)
    }

    pub(crate) const fn cube_dimension(self) -> CubeDim {
        CubeDim::new_1d(self.geometry.resolved_width())
    }
}

pub(crate) struct CheckedTensor {
    pub(crate) tensor: TensorHandle,
    pub(crate) values: Vec<f32>,
}

pub(crate) fn upload_tensor(
    client: &Client,
    dimensions: &[usize],
    values: &[f32],
) -> Result<TensorHandle, CubeClGraphError> {
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    let handle = client.create_from_slice(f32::as_bytes(values));
    Ok(TensorHandle::new_contiguous(
        dimensions.to_vec(),
        handle,
        native_binary32_storage()?,
    ))
}

pub(crate) fn empty_tensor(
    client: &Client,
    stage: CubeClGraphStage,
    dimensions: &[usize],
) -> Result<TensorHandle, CubeClGraphError> {
    let element_count = dimensions.iter().copied().product::<usize>();
    let byte_count = element_count.checked_mul(size_of::<f32>()).ok_or(
        CubeClGraphError::AllocationByteCountOutOfRange {
            stage,
            element_count,
        },
    )?;
    Ok(TensorHandle::new_contiguous(
        dimensions.to_vec(),
        client.empty(byte_count),
        native_binary32_storage()?,
    ))
}

pub(crate) fn read_checked(
    client: &Client,
    tensor: TensorHandle,
    stage: CubeClGraphStage,
    element_count: usize,
) -> Result<Vec<f32>, CubeClGraphError> {
    read_checked_with(stage, element_count, || {
        client
            .read_one(tensor.handle)
            .map_err(|error| error.to_string())
    })
}

pub(crate) fn read_checked_with<B: std::ops::Deref<Target = [u8]>>(
    stage: CubeClGraphStage,
    element_count: usize,
    read: impl FnOnce() -> Result<B, String>,
) -> Result<Vec<f32>, CubeClGraphError> {
    #[cfg(test)]
    crate::transfer_observation::graph(stage);
    let bytes = read().map_err(|detail| CubeClGraphError::Runtime {
        operation: stage.identifier(),
        detail,
    })?;
    let expected = element_count.checked_mul(size_of::<f32>()).ok_or(
        CubeClGraphError::AllocationByteCountOutOfRange {
            stage,
            element_count,
        },
    )?;
    if bytes.len() != expected {
        return Err(CubeClGraphError::ReadbackByteCountMismatch {
            stage,
            expected,
            actual: bytes.len(),
        });
    }
    let values = f32::from_bytes(&bytes).to_vec();
    if let Some(index) = first_nonfinite(&values) {
        return Err(CubeClGraphError::NonFiniteMaterialized { stage, index });
    }
    Ok(values)
}

pub(crate) fn read_check_and_reload(
    client: &Client,
    tensor: TensorHandle,
    stage: CubeClGraphStage,
    dimensions: &[usize],
) -> Result<CheckedTensor, CubeClGraphError> {
    let element_count = dimensions.iter().copied().product::<usize>();
    let values = read_checked(client, tensor, stage, element_count)?;
    let tensor = upload_tensor(client, dimensions, &values)?;
    Ok(CheckedTensor { tensor, values })
}

pub(crate) fn flush(client: &Client, operation: &'static str) -> Result<(), CubeClGraphError> {
    client.flush().map_err(|error| CubeClGraphError::Runtime {
        operation,
        detail: error.to_string(),
    })
}

fn native_binary32_storage() -> Result<ElemType, CubeClGraphError> {
    Ok(f32::elem_type_native())
}

#[cfg(test)]
pub(crate) fn assert_bits(case_id: &str, field: &str, observed: &[f32], expected: &[f32]) {
    let observed_bits: Vec<_> = observed.iter().map(|value| value.to_bits()).collect();
    let expected_bits: Vec<_> = expected.iter().map(|value| value.to_bits()).collect();
    assert_eq!(observed_bits, expected_bits, "{case_id}:{field}");
}
