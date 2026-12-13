//! Host-only CubeCL projection and exact native-half destination storage.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use half::bf16;
use kamerton_contracts::v1::ElementDataType;

use super::view::DirectHostView;
use super::{
    DTypeConversionHostRequest, DTypeConversionResult, DTypeConversionSource,
    DTypeConversionValues, kernel,
};
use crate::{CubeClGraphError, CubeClGraphStage};

/// Executes one frozen direct dtype-conversion route through a host materialization boundary.
///
/// Admitted routes are fp32-to-fp32, fp32-to-bf16, and bf16-to-bf16. CubeCL projects the admitted
/// source view into fresh fp32 storage. A bf16 source is widened exactly before upload, and the
/// `half::bf16` native conversion owns every bf16 destination store after the fp32 projection is
/// verified bit-for-bit. This avoids relying on a physical backend's bf16 subnormal behavior and
/// contains no second RNE implementation. The result is always fresh, zero-offset, and canonical
/// row-major. This probe is nonresident, unregistered, arithmetic-unattested, and not
/// conformance-eligible; no physical-backend dtype claim follows.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] on runtime, allocation, synchronization, readback, projection
/// integrity, or nonfinite destination failure. Unsupported routes and views are refused during
/// request construction.
pub fn execute_dtype_conversion_unattested(
    device: &cubecl::Device,
    request: DTypeConversionHostRequest<'_>,
) -> Result<DTypeConversionResult, CubeClGraphError> {
    let client = device.client();
    let projected = project_source(&client, request.view, request.source)?;
    verify_projection(request.view, request.source, &projected)?;
    let values = match request.destination {
        ElementDataType::Binary32 => DTypeConversionValues::Binary32(projected),
        ElementDataType::BFloat16 => DTypeConversionValues::BFloat16(store_bfloat16(projected)?),
        destination => {
            return Err(CubeClGraphError::UnsupportedDestinationDataType { destination });
        }
    };
    Ok(DTypeConversionResult::new(
        request.view.shape().clone(),
        values,
    ))
}

fn project_source(
    client: &Client,
    view: DirectHostView<'_>,
    source: DTypeConversionSource<'_>,
) -> Result<Vec<f32>, CubeClGraphError> {
    match source {
        DTypeConversionSource::Binary32(values) => project_binary32(client, view, values),
        DTypeConversionSource::BFloat16(values) => {
            let widened: Vec<_> = values.iter().copied().map(f32::from).collect();
            project_binary32(client, view, &widened)
        }
    }
}

fn project_binary32(
    client: &Client,
    view: DirectHostView<'_>,
    values: &[f32],
) -> Result<Vec<f32>, CubeClGraphError> {
    let source = upload_source_view(client, view, values)?;
    let result = empty_result(client, view)?;
    kernel::launch(client, view.element_count(), &source, &result)?;
    crate::graph_support::read_checked(
        client,
        result,
        CubeClGraphStage::DTypeConversionResult,
        view.element_count(),
    )
}

fn upload_source_view(
    client: &Client,
    view: DirectHostView<'_>,
    values: &[f32],
) -> Result<TensorHandle, CubeClGraphError> {
    let byte_offset = view
        .storage_offset()
        .checked_mul(size_of::<f32>())
        .and_then(|value| u64::try_from(value).ok())
        .ok_or(CubeClGraphError::ViewExtentOverflow)?;
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    let handle = client
        .create_from_slice(f32::as_bytes(values))
        .offset_start(byte_offset);
    Ok(TensorHandle::new(
        handle,
        view.dimensions().to_vec(),
        view.strides().to_vec(),
        f32::cube_type(),
    ))
}

fn empty_result(
    client: &Client,
    view: DirectHostView<'_>,
) -> Result<TensorHandle, CubeClGraphError> {
    let stage = CubeClGraphStage::DTypeConversionResult;
    let byte_count = view.element_count().checked_mul(size_of::<f32>()).ok_or(
        CubeClGraphError::AllocationByteCountOutOfRange {
            stage,
            element_count: view.element_count(),
        },
    )?;
    Ok(TensorHandle::new_contiguous(
        view.dimensions().to_vec(),
        client.empty(byte_count),
        f32::cube_type(),
    ))
}

fn verify_projection(
    view: DirectHostView<'_>,
    source: DTypeConversionSource<'_>,
    projected: &[f32],
) -> Result<(), CubeClGraphError> {
    let stage = CubeClGraphStage::DTypeConversionResult;
    for (logical_index, observed) in projected.iter().copied().enumerate() {
        let storage_index = view.storage_index(logical_index)?;
        let expected = source.binary32_at(storage_index, f32::from).ok_or(
            CubeClGraphError::ViewOutOfBounds {
                maximum_address: storage_index,
                storage_extent: source.len(),
            },
        )?;
        if observed.to_bits() != expected.to_bits() {
            return Err(CubeClGraphError::Runtime {
                operation: stage.identifier(),
                detail: format!("fp32 projection changed bits at logical index {logical_index}"),
            });
        }
    }
    Ok(())
}

fn store_bfloat16(projected: Vec<f32>) -> Result<Vec<bf16>, CubeClGraphError> {
    let values: Vec<_> = projected.into_iter().map(bf16::from_f32).collect();
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::DTypeConversionResult,
            index,
        });
    }
    Ok(values)
}
