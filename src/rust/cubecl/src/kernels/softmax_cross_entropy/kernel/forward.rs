//! Stable staged fp32 softmax-cross-entropy forward kernels with fixed-tree reductions.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use super::super::SoftmaxDimensions;
use crate::graph_support::{GraphDispatchGeometry, flush, reduction};
use crate::{CubeClGraphError, CubeClGraphStage};

#[cube(launch)]
fn shifted_logit_kernel(
    logits: &Tensor<f32>,
    row_maximum: &Tensor<f32>,
    shifted_logit: &mut Tensor<f32>,
    #[comptime] output_width: usize,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= shifted_logit.len() {
        terminate!();
    }
    let batch_index = element_index / output_width;
    shifted_logit[element_index] = logits[element_index] - row_maximum[batch_index];
}

#[cube(launch)]
fn exponential_kernel(shifted_logit: &Tensor<f32>, exponential: &mut Tensor<f32>) {
    let element_index = ABSOLUTE_POS;
    if element_index >= exponential.len() {
        terminate!();
    }
    exponential[element_index] = shifted_logit[element_index].exp();
}

#[cube(launch)]
fn first_maximum_column_kernel(
    shifted_logit: &Tensor<f32>,
    first_maximum_column: &mut Tensor<u32>,
    #[comptime] output_width: usize,
) {
    let batch_index = ABSOLUTE_POS;
    if batch_index >= first_maximum_column.len() {
        terminate!();
    }
    let row_start = batch_index * output_width;
    let mut found = false;
    let mut column = 0_u32;
    for offset in 0..output_width {
        if !found && shifted_logit[row_start + offset] == 0.0_f32 {
            column = u32::cast_from(offset);
            found = true;
        }
    }
    first_maximum_column[batch_index] = column;
}

#[cube(launch)]
fn non_maximum_exponential_kernel(
    exponential: &Tensor<f32>,
    first_maximum_column: &Tensor<u32>,
    non_maximum_exponential: &mut Tensor<f32>,
    #[comptime] output_width: usize,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= non_maximum_exponential.len() {
        terminate!();
    }
    let batch_index = element_index / output_width;
    let column_index = u32::cast_from(element_index - batch_index * output_width);
    non_maximum_exponential[element_index] = if column_index == first_maximum_column[batch_index] {
        0.0_f32
    } else {
        exponential[element_index]
    };
}

#[cube(launch)]
fn denominator_kernel(non_maximum_sum: &Tensor<f32>, denominator: &mut Tensor<f32>) {
    let batch_index = ABSOLUTE_POS;
    if batch_index >= denominator.len() {
        terminate!();
    }
    denominator[batch_index] = 1.0_f32 + non_maximum_sum[batch_index];
}

#[cube(launch)]
fn probability_kernel(
    exponential: &Tensor<f32>,
    denominator: &Tensor<f32>,
    probability: &mut Tensor<f32>,
    #[comptime] output_width: usize,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= probability.len() {
        terminate!();
    }
    let batch_index = element_index / output_width;
    probability[element_index] = exponential[element_index] / denominator[batch_index];
}

#[cube]
fn compensated_log1p_nonnegative(value: f32) -> f32 {
    // Pure binary32 Sterbenz-compensated log1p; avoids cubecl-cpu/cubecl-llvm 0.11 lowering
    // Log1pOp via cubecl-core's `(x + 1.0).ln()` polyfill.
    if value < 0.5_f32 {
        let one_plus = 1.0_f32 + value;
        let rounded_delta = one_plus - 1.0_f32;
        one_plus.ln() + (value - rounded_delta) / one_plus
    } else {
        (1.0_f32 + value).ln()
    }
}

#[cube(launch)]
fn log_denominator_kernel(non_maximum_sum: &Tensor<f32>, log_denominator: &mut Tensor<f32>) {
    let batch_index = ABSOLUTE_POS;
    if batch_index >= log_denominator.len() {
        terminate!();
    }
    log_denominator[batch_index] = compensated_log1p_nonnegative(non_maximum_sum[batch_index]);
}

#[cube(launch)]
fn selected_logit_delta_kernel(
    selected_logit: &Tensor<f32>,
    row_maximum: &Tensor<f32>,
    selected_logit_delta: &mut Tensor<f32>,
) {
    let batch_index = ABSOLUTE_POS;
    if batch_index >= selected_logit_delta.len() {
        terminate!();
    }
    selected_logit_delta[batch_index] = row_maximum[batch_index] - selected_logit[batch_index];
}

#[cube(launch)]
fn row_loss_kernel(
    log_denominator: &Tensor<f32>,
    selected_logit_delta: &Tensor<f32>,
    row_loss: &mut Tensor<f32>,
) {
    let batch_index = ABSOLUTE_POS;
    if batch_index >= row_loss.len() {
        terminate!();
    }
    row_loss[batch_index] = log_denominator[batch_index] + selected_logit_delta[batch_index];
}

pub(in crate::softmax_cross_entropy) fn launch_row_maximum(
    client: &Client,
    dimensions: SoftmaxDimensions,
    logits: &TensorHandle,
    row_maximum: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    reduction::maximum_rows(
        client,
        CubeClGraphStage::SoftmaxRowMaximum,
        dimensions.matrix(),
        logits,
        row_maximum,
    )?;
    flush(client, "softmax row-maximum flush")
}

pub(in crate::softmax_cross_entropy) fn launch_shifted_logit(
    client: &Client,
    dimensions: SoftmaxDimensions,
    logits: &TensorHandle,
    row_maximum: &TensorHandle,
    shifted_logit: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxShiftedLogit,
        dimensions.element_count,
    )?;
    shifted_logit_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        logits.clone().into_arg(),
        row_maximum.clone().into_arg(),
        shifted_logit.clone().into_arg(),
        dimensions.output_width,
    );
    flush(client, "softmax shifted-logit flush")
}

pub(in crate::softmax_cross_entropy) fn launch_exponential(
    client: &Client,
    dimensions: SoftmaxDimensions,
    shifted_logit: &TensorHandle,
    exponential: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxExponential,
        dimensions.element_count,
    )?;
    exponential_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        shifted_logit.clone().into_arg(),
        exponential.clone().into_arg(),
    );
    flush(client, "softmax exponential flush")
}

pub(in crate::softmax_cross_entropy) fn launch_first_maximum_column(
    client: &Client,
    dimensions: SoftmaxDimensions,
    shifted_logit: &TensorHandle,
) -> Result<TensorHandle, CubeClGraphError> {
    let byte_count = dimensions.batch_size.checked_mul(size_of::<u32>()).ok_or(
        CubeClGraphError::AllocationByteCountOutOfRange {
            stage: CubeClGraphStage::SoftmaxRowMaximum,
            element_count: dimensions.batch_size,
        },
    )?;
    let first_maximum_column = TensorHandle::new_contiguous(
        vec![dimensions.batch_size],
        client.empty(byte_count),
        u32::elem_type_native(),
    );
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxRowMaximum,
        dimensions.batch_size,
    )?;
    first_maximum_column_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        shifted_logit.clone().into_arg(),
        first_maximum_column.clone().into_arg(),
        dimensions.output_width,
    );
    flush(client, "softmax first-maximum-column flush")?;
    Ok(first_maximum_column)
}

pub(in crate::softmax_cross_entropy) fn launch_non_maximum_exponential(
    client: &Client,
    dimensions: SoftmaxDimensions,
    exponential: &TensorHandle,
    first_maximum_column: &TensorHandle,
    non_maximum_exponential: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxExponential,
        dimensions.element_count,
    )?;
    non_maximum_exponential_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        exponential.clone().into_arg(),
        first_maximum_column.clone().into_arg(),
        non_maximum_exponential.clone().into_arg(),
        dimensions.output_width,
    );
    flush(client, "softmax non-maximum-exponential flush")
}

pub(in crate::softmax_cross_entropy) fn launch_non_maximum_sum(
    client: &Client,
    dimensions: SoftmaxDimensions,
    non_maximum_exponential: &TensorHandle,
    non_maximum_sum: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    reduction::sum_rows(
        client,
        CubeClGraphStage::SoftmaxDenominator,
        dimensions.matrix(),
        non_maximum_exponential,
        non_maximum_sum,
    )?;
    flush(client, "softmax non-maximum-sum flush")
}

pub(in crate::softmax_cross_entropy) fn launch_denominator(
    client: &Client,
    dimensions: SoftmaxDimensions,
    non_maximum_sum: &TensorHandle,
    denominator: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxDenominator,
        dimensions.batch_size,
    )?;
    denominator_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        non_maximum_sum.clone().into_arg(),
        denominator.clone().into_arg(),
    );
    flush(client, "softmax denominator flush")
}

pub(in crate::softmax_cross_entropy) fn launch_probability(
    client: &Client,
    dimensions: SoftmaxDimensions,
    exponential: &TensorHandle,
    denominator: &TensorHandle,
    probability: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxProbability,
        dimensions.element_count,
    )?;
    probability_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        exponential.clone().into_arg(),
        denominator.clone().into_arg(),
        probability.clone().into_arg(),
        dimensions.output_width,
    );
    flush(client, "softmax probability flush")
}

pub(in crate::softmax_cross_entropy) fn launch_log_denominator(
    client: &Client,
    dimensions: SoftmaxDimensions,
    denominator: &TensorHandle,
    log_denominator: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxLogDenominator,
        dimensions.batch_size,
    )?;
    log_denominator_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        denominator.clone().into_arg(),
        log_denominator.clone().into_arg(),
    );
    flush(client, "softmax log-denominator flush")
}

pub(in crate::softmax_cross_entropy) fn launch_selected_logit_delta(
    client: &Client,
    dimensions: SoftmaxDimensions,
    selected_logit: &TensorHandle,
    row_maximum: &TensorHandle,
    selected_logit_delta: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxSelectedLogitDelta,
        dimensions.batch_size,
    )?;
    selected_logit_delta_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        selected_logit.clone().into_arg(),
        row_maximum.clone().into_arg(),
        selected_logit_delta.clone().into_arg(),
    );
    flush(client, "softmax selected-logit-delta flush")
}

pub(in crate::softmax_cross_entropy) fn launch_row_loss(
    client: &Client,
    dimensions: SoftmaxDimensions,
    log_denominator: &TensorHandle,
    selected_logit_delta: &TensorHandle,
    row_loss: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxRowLoss,
        dimensions.batch_size,
    )?;
    row_loss_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        log_denominator.clone().into_arg(),
        selected_logit_delta.clone().into_arg(),
        row_loss.clone().into_arg(),
    );
    flush(client, "softmax row-loss flush")
}

pub(in crate::softmax_cross_entropy) fn launch_loss(
    client: &Client,
    dimensions: SoftmaxDimensions,
    row_loss: &TensorHandle,
    loss: &TensorHandle,
) -> Result<TensorHandle, CubeClGraphError> {
    reduction::mean_rows(
        client,
        CubeClGraphStage::SoftmaxCrossEntropyLoss,
        [1, dimensions.batch_size],
        row_loss,
        loss,
        "softmax cross-entropy-loss flush",
    )
}

fn geometry(
    client: &Client,
    stage: CubeClGraphStage,
    element_count: usize,
) -> Result<GraphDispatchGeometry, CubeClGraphError> {
    GraphDispatchGeometry::for_stage(client, stage, element_count)
}
