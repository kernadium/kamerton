//! Exact indexed device read of the stored FP32 logit; no arithmetic or host logit copy.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use super::super::{SoftmaxDimensions, validate_class_indices};
use crate::graph_support::{GraphDispatchGeometry, PassStatus, empty_tensor, flush};
use crate::{CubeClGraphError, CubeClGraphStage};

/// Gathers each row's selected logit; the result's finite check is read when `status`'s pass is.
pub(in crate::softmax_cross_entropy) fn gather_selected_logit(
    client: &Client,
    status: &PassStatus,
    dimensions: SoftmaxDimensions,
    logits: &TensorHandle,
    indices: &[u32],
) -> Result<TensorHandle, CubeClGraphError> {
    validate_class_indices(indices, dimensions.output_width)?;
    crate::host_boundary::require_count(
        crate::CubeClGraphTensorRole::ClassIndex,
        dimensions.batch_size,
        indices.len(),
    )?;
    let stage = CubeClGraphStage::SoftmaxSelectedLogitDelta;
    let output = empty_tensor(client, stage, &[dimensions.batch_size])?;
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    let indices = TensorHandle::new_contiguous(
        vec![dimensions.batch_size],
        client.create_from_slice(u32::as_bytes(indices)),
        u32::elem_type_native(),
    );
    let geometry = GraphDispatchGeometry::for_stage(client, stage, dimensions.batch_size)?;
    selected_logit_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        logits.clone().into_arg(),
        indices.into_arg(),
        output.clone().into_arg(),
        dimensions.output_width,
    );
    flush(client, "selected logit gather flush")?;
    status.check_finite(client, &output, stage)?;
    Ok(output)
}

#[cube(launch)]
fn selected_logit_kernel(
    logits: &Tensor<f32>,
    indices: &Tensor<u32>,
    output: &mut Tensor<f32>,
    #[comptime] width: usize,
) {
    let row = ABSOLUTE_POS;
    if row >= output.len() {
        terminate!();
    }
    output[row] = logits[row * width + usize::cast_from(indices[row])];
}
