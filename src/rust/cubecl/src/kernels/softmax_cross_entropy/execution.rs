//! Host-only staged execution for CubeCL softmax cross entropy.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use super::{
    SoftmaxCrossEntropyBackwardHostRequest, SoftmaxCrossEntropyBackwardResult,
    SoftmaxCrossEntropyForwardHostRequest, SoftmaxCrossEntropyForwardResult, SoftmaxDimensions,
    kernel, require_softmax_batch_size, validate_class_indices,
};
use crate::graph_support::{PassStatus, empty_tensor, read_checked, upload_tensor};
use crate::{CubeClGraphError, CubeClGraphStage};

/// Executes stable staged fp32 softmax-cross-entropy forward through CubeCL.
///
/// Row maximum, shifted logit, exponential, denominator, probability, log denominator, selected
/// logit delta, row loss, and batch-mean loss are distinct device-resident, finite-checked stores.
/// Reductions use a forced atomics-free shared-memory tree, with a separate final mean division.
/// After typed range validation, this host probe
/// materializes the selected logits rather than claiming a resident uint32 class-index binding.
/// Only the public loss and probability are read back. The probability then stays in a fresh
/// host-owned one-use state for backward, not a graph-authenticated cache. This route is untuned,
/// arithmetic-unattested, unregistered, and not conformance-eligible.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] on allocation, launch, synchronization, readback, denominator, or
/// nonfinite-stage failure. No result or cache state is published on failure.
pub fn execute_softmax_cross_entropy_forward_unattested(
    device: &cubecl::Device,
    request: SoftmaxCrossEntropyForwardHostRequest<'_>,
) -> Result<SoftmaxCrossEntropyForwardResult, CubeClGraphError> {
    let client = device.client();
    let dimensions = SoftmaxDimensions::from_shape(request.shape);
    let inputs = SoftmaxInputs::upload(&client, dimensions, request.logits, request.class_index)?;
    let status = PassStatus::default();
    let staged = execute_forward(&client, &status, dimensions, &inputs);
    status.finish(&client)?;
    let (probability, loss) = staged?;
    Ok(SoftmaxCrossEntropyForwardResult {
        logits_shape: request.shape.shared().clone(),
        dimensions,
        loss,
        softmax_probability: read_checked(
            &client,
            probability.probability,
            CubeClGraphStage::SoftmaxProbability,
            dimensions.element_count,
        )?,
        probability_available: true,
    })
}

/// Executes the fp32 softmax-cross-entropy logits derivative from the exact retained probability.
///
/// Each element stores `probability - selected_indicator`, divides that stored value by batch size,
/// then multiplies the stored mean gradient by the arbitrary rank-zero upstream derivative. The
/// typed host boundary materializes the selected indicator instead of claiming a resident uint32
/// class-index binding. The retained host state is marked consumed only after the fresh result
/// passes finite readback. This remains an arithmetic-unattested, unregistered, nonresident host
/// probe rather than the final authenticated graph cache path.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] without consuming the probability when request validation,
/// allocation, launch, synchronization, readback, or finite-stage validation fails. Reuse after a
/// successful backward call returns a typed stale-cache refusal.
pub fn execute_softmax_cross_entropy_backward_unattested(
    device: &cubecl::Device,
    forward: &mut SoftmaxCrossEntropyForwardResult,
    request: SoftmaxCrossEntropyBackwardHostRequest<'_>,
) -> Result<SoftmaxCrossEntropyBackwardResult, CubeClGraphError> {
    validate_backward(forward, request)?;
    let client = device.client();
    let dimensions = forward.dimensions;
    let inputs = SoftmaxBackwardInputs::upload(
        &client,
        dimensions,
        &forward.softmax_probability,
        request.class_index,
    )?;
    let status = PassStatus::default();
    let logits_gradient =
        execute_logits_gradient(&client, &status, dimensions, &inputs, request.loss_gradient);
    status.finish(&client)?;
    let logits_gradient = logits_gradient?;
    forward.probability_available = false;
    Ok(SoftmaxCrossEntropyBackwardResult {
        logits_shape: forward.logits_shape.clone(),
        logits_gradient: read_checked(
            &client,
            logits_gradient,
            CubeClGraphStage::SoftmaxLogitsGradient,
            dimensions.element_count,
        )?,
    })
}

pub(super) struct SoftmaxInputs {
    pub(super) logits: TensorHandle,
    pub(super) selected_logit: TensorHandle,
}

impl SoftmaxInputs {
    fn upload(
        client: &Client,
        dimensions: SoftmaxDimensions,
        logits: &[f32],
        class_index: &[u32],
    ) -> Result<Self, CubeClGraphError> {
        Ok(Self {
            logits: upload_tensor(client, &dimensions.matrix(), logits)?,
            selected_logit: upload_tensor(
                client,
                &[dimensions.batch_size],
                &materialize_selected_logit(logits, class_index, dimensions.output_width),
            )?,
        })
    }
}

pub(super) struct SoftmaxBackwardInputs {
    pub(super) softmax_probability: TensorHandle,
    pub(super) selected_indicator: TensorHandle,
}

impl SoftmaxBackwardInputs {
    fn upload(
        client: &Client,
        dimensions: SoftmaxDimensions,
        softmax_probability: &[f32],
        class_index: &[u32],
    ) -> Result<Self, CubeClGraphError> {
        Self::from_probability(
            client,
            dimensions,
            upload_tensor(client, &dimensions.matrix(), softmax_probability)?,
            class_index,
        )
    }

    pub(super) fn from_probability(
        client: &Client,
        dimensions: SoftmaxDimensions,
        softmax_probability: TensorHandle,
        class_index: &[u32],
    ) -> Result<Self, CubeClGraphError> {
        Ok(Self {
            softmax_probability,
            selected_indicator: upload_tensor(
                client,
                &dimensions.matrix(),
                &materialize_selected_indicator(dimensions, class_index),
            )?,
        })
    }
}

pub(super) struct ForwardProbability {
    row_maximum: TensorHandle,
    non_maximum_sum: TensorHandle,
    pub(super) probability: TensorHandle,
}

/// Launches the probability forward of the probe: its probability stages, then the loss read over
/// them with the checks launched before it.
fn execute_forward(
    client: &Client,
    status: &PassStatus,
    dimensions: SoftmaxDimensions,
    inputs: &SoftmaxInputs,
) -> Result<(ForwardProbability, f32), CubeClGraphError> {
    let probability = execute_probability(client, status, dimensions, inputs)?;
    let loss = execute_loss(client, status, dimensions, inputs, &probability)?;
    Ok((probability, loss))
}

pub(super) fn execute_probability(
    client: &Client,
    status: &PassStatus,
    dimensions: SoftmaxDimensions,
    inputs: &SoftmaxInputs,
) -> Result<ForwardProbability, CubeClGraphError> {
    let row_maximum = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxRowMaximum,
        &[dimensions.batch_size],
        |output| kernel::launch_row_maximum(client, dimensions, &inputs.logits, output),
    )?;
    let shifted_logit = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxShiftedLogit,
        &dimensions.matrix(),
        |output| {
            kernel::launch_shifted_logit(client, dimensions, &inputs.logits, &row_maximum, output)
        },
    )?;
    let exponential = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxExponential,
        &dimensions.matrix(),
        |output| kernel::launch_exponential(client, dimensions, &shifted_logit, output),
    )?;
    let first_maximum_column =
        kernel::launch_first_maximum_column(client, dimensions, &shifted_logit)?;
    let non_maximum_exponential = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxExponential,
        &dimensions.matrix(),
        |output| {
            kernel::launch_non_maximum_exponential(
                client,
                dimensions,
                &exponential,
                &first_maximum_column,
                output,
            )
        },
    )?;
    let non_maximum_sum = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxDenominator,
        &[dimensions.batch_size],
        |output| {
            kernel::launch_non_maximum_sum(client, dimensions, &non_maximum_exponential, output)
        },
    )?;
    let denominator = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxDenominator,
        &[dimensions.batch_size],
        |output| kernel::launch_denominator(client, dimensions, &non_maximum_sum, output),
    )?;
    status.check_positive(client, &denominator, CubeClGraphStage::SoftmaxDenominator)?;
    let probability = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxProbability,
        &dimensions.matrix(),
        |output| kernel::launch_probability(client, dimensions, &exponential, &denominator, output),
    )?;
    Ok(ForwardProbability {
        row_maximum,
        non_maximum_sum,
        probability,
    })
}

fn execute_loss(
    client: &Client,
    status: &PassStatus,
    dimensions: SoftmaxDimensions,
    inputs: &SoftmaxInputs,
    probability: &ForwardProbability,
) -> Result<f32, CubeClGraphError> {
    let launched = launch_loss_tensor(client, status, dimensions, inputs, probability)?;
    status.read_launched(client)?;
    Ok(read_checked(
        client,
        launched.loss_tensor,
        CubeClGraphStage::SoftmaxCrossEntropyLoss,
        1,
    )?[0])
}

pub(super) struct LaunchedSoftmaxLoss {
    pub(super) loss_tensor: TensorHandle,
    pub(super) loss_sums: TensorHandle,
    pub(super) row_loss: TensorHandle,
}

pub(super) fn launch_loss_tensor(
    client: &Client,
    status: &PassStatus,
    dimensions: SoftmaxDimensions,
    inputs: &SoftmaxInputs,
    probability: &ForwardProbability,
) -> Result<LaunchedSoftmaxLoss, CubeClGraphError> {
    let log_denominator = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxLogDenominator,
        &[dimensions.batch_size],
        |output| {
            kernel::launch_log_denominator(client, dimensions, &probability.non_maximum_sum, output)
        },
    )?;
    let selected_logit_delta = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxSelectedLogitDelta,
        &[dimensions.batch_size],
        |output| {
            kernel::launch_selected_logit_delta(
                client,
                dimensions,
                &inputs.selected_logit,
                &probability.row_maximum,
                output,
            )
        },
    )?;
    let row_loss = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxRowLoss,
        &[dimensions.batch_size],
        |output| {
            kernel::launch_row_loss(
                client,
                dimensions,
                &log_denominator,
                &selected_logit_delta,
                output,
            )
        },
    )?;
    let loss_tensor = empty_tensor(client, CubeClGraphStage::SoftmaxCrossEntropyLoss, &[])?;
    let loss_sums = kernel::launch_loss(client, dimensions, &row_loss, &loss_tensor)?;
    Ok(LaunchedSoftmaxLoss {
        loss_tensor,
        loss_sums,
        row_loss,
    })
}

pub(super) fn execute_logits_gradient(
    client: &Client,
    status: &PassStatus,
    dimensions: SoftmaxDimensions,
    inputs: &SoftmaxBackwardInputs,
    loss_gradient: f32,
) -> Result<TensorHandle, CubeClGraphError> {
    let centered = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxCenteredProbability,
        &dimensions.matrix(),
        |output| {
            kernel::launch_centered_probability(
                client,
                dimensions,
                &inputs.softmax_probability,
                &inputs.selected_indicator,
                output,
            )
        },
    )?;
    let mean_gradient = checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxMeanGradient,
        &dimensions.matrix(),
        |output| kernel::launch_mean_gradient(client, dimensions, &centered, output),
    )?;
    checked_stage(
        client,
        status,
        CubeClGraphStage::SoftmaxLogitsGradient,
        &dimensions.matrix(),
        |output| {
            kernel::launch_logits_gradient(
                client,
                dimensions,
                &mean_gradient,
                output,
                loss_gradient,
            )
        },
    )
}

fn validate_backward(
    forward: &SoftmaxCrossEntropyForwardResult,
    request: SoftmaxCrossEntropyBackwardHostRequest<'_>,
) -> Result<(), CubeClGraphError> {
    require_softmax_batch_size(
        forward.dimensions.batch_size,
        request.class_index_batch_size,
    )?;
    validate_class_indices(request.class_index, forward.dimensions.output_width)?;
    if !forward.probability_available {
        return Err(CubeClGraphError::StaleOrMissingSoftmaxProbability);
    }
    Ok(())
}

/// Launches one stage into a fresh output and its finite check into `status`'s pass.
fn checked_stage(
    client: &Client,
    status: &PassStatus,
    stage: CubeClGraphStage,
    dimensions: &[usize],
    launch: impl FnOnce(&TensorHandle) -> Result<(), CubeClGraphError>,
) -> Result<TensorHandle, CubeClGraphError> {
    let output = empty_tensor(client, stage, dimensions)?;
    launch(&output)?;
    status.check_finite(client, &output, stage)?;
    Ok(output)
}

fn materialize_selected_logit(
    logits: &[f32],
    class_index: &[u32],
    output_width: usize,
) -> Vec<f32> {
    // This bounded host-only adapter follows typed class-range validation. It is not a resident
    // class-index representation and must disappear when a physical uint32 binding is admitted.
    let mut selected_logit = Vec::with_capacity(class_index.len());
    for (batch_index, selected_class) in class_index.iter().copied().enumerate() {
        let row_start = batch_index * output_width;
        let mut value = logits[row_start];
        for output_index in 0..output_width {
            if u32::try_from(output_index) == Ok(selected_class) {
                value = logits[row_start + output_index];
            }
        }
        selected_logit.push(value);
    }
    selected_logit
}

fn materialize_selected_indicator(dimensions: SoftmaxDimensions, class_index: &[u32]) -> Vec<f32> {
    // This bounded host-only adapter follows typed class-range validation. It is not a resident
    // class-index representation and must disappear when a physical uint32 binding is admitted.
    let mut selected_indicator = Vec::with_capacity(dimensions.element_count);
    for selected_class in class_index {
        for output_index in 0..dimensions.output_width {
            selected_indicator.push(if u32::try_from(output_index) == Ok(*selected_class) {
                1.0
            } else {
                0.0
            });
        }
    }
    selected_indicator
}
