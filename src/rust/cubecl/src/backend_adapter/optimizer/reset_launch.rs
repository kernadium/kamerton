//! Launch adapters for fresh resident optimizer-reset candidates.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use super::phase_status::{PhaseStatus, StatusBatch};
use super::reset_kernel::{reset_ages_kernel, reset_parameter_kernel};
use super::step_launch::{Q8CodecLaunch, launch_q8_decode, launch_q8_encode};
use crate::optimizer::OptimizerResetError;
use crate::optimizer::device_bindings::{
    CodebookTensors, ResetAgeTensors, ResetBinaryMomentTensors, ResetParameterTensors,
    ResetQ8MomentTensors,
};

pub(super) fn reset_ages(
    client: &Client,
    batch: &StatusBatch,
    tensors: ResetAgeTensors<'_, TensorHandle>,
) -> Result<(), OptimizerResetError> {
    let phase = PhaseStatus::new(client, tensors.current_first, "optimizer reset cohort ages")?;
    let geometry = phase.geometry();
    reset_ages_kernel::launch(
        client,
        CubeCount::Static(geometry.cube_count(), 1, 1),
        CubeDim::new_1d(geometry.resolved_width()),
        tensors.current_first.clone().into_arg(),
        tensors.current_second.clone().into_arg(),
        tensors.current_update_count.clone().into_arg(),
        tensors.selected_cohorts.clone().into_arg(),
        tensors.next_first.clone().into_arg(),
        tensors.next_second.clone().into_arg(),
        tensors.next_update_count.clone().into_arg(),
        phase.tensor().clone().into_arg(),
    );
    phase.enqueue(client, batch, "optimizer reset cohort ages");
    Ok(())
}

pub(super) fn reset_binary32(
    client: &Client,
    batch: &StatusBatch,
    parameter: ResetParameterTensors<'_, TensorHandle>,
    moments: ResetBinaryMomentTensors<'_, TensorHandle>,
) -> Result<(), OptimizerResetError> {
    reset_parameter(
        client,
        batch,
        &parameter,
        moments.current_first,
        moments.current_second,
        moments.next_first,
        moments.next_second,
    )
}

pub(super) fn reset_q8(
    client: &Client,
    batch: &StatusBatch,
    parameter: ResetParameterTensors<'_, TensorHandle>,
    moments: ResetQ8MomentTensors<'_, TensorHandle>,
    codebooks: &CodebookTensors<TensorHandle>,
) -> Result<(), OptimizerResetError> {
    let codec = Q8CodecLaunch {
        current_first_codes: moments.current_first_codes,
        current_first_scales: moments.current_first_scales,
        current_second_codes: moments.current_second_codes,
        current_second_scales: moments.current_second_scales,
        cohort_mapping: moments.cohort_mapping,
        cohorts: moments.selected_cohorts,
        decoded_first: moments.decoded_first,
        decoded_second: moments.decoded_second,
        next_first: moments.next_first,
        next_second: moments.next_second,
        next_first_codes: moments.next_first_codes,
        next_first_scales: moments.next_first_scales,
        next_second_codes: moments.next_second_codes,
        next_second_scales: moments.next_second_scales,
        changed_blocks: moments.changed_blocks,
    };
    launch_q8_decode(
        client,
        batch,
        &codec,
        codebooks,
        "optimizer reset q8 decode",
    )?;
    reset_parameter(
        client,
        batch,
        &parameter,
        moments.decoded_first,
        moments.decoded_second,
        moments.next_first,
        moments.next_second,
    )?;
    launch_q8_encode(
        client,
        &codec,
        codebooks,
        "optimizer reset q8 canonical re-encode",
    )?;
    Ok(())
}

fn reset_parameter(
    client: &Client,
    batch: &StatusBatch,
    parameter: &ResetParameterTensors<'_, TensorHandle>,
    current_first: &TensorHandle,
    current_second: &TensorHandle,
    next_first: &TensorHandle,
    next_second: &TensorHandle,
) -> Result<(), OptimizerResetError> {
    let phase = PhaseStatus::new(
        client,
        parameter.current_parameter,
        "optimizer reset parameter and moments",
    )?;
    let geometry = phase.geometry();
    reset_parameter_kernel::launch(
        client,
        CubeCount::Static(geometry.cube_count(), 1, 1),
        CubeDim::new_1d(geometry.resolved_width()),
        parameter.current_parameter.clone().into_arg(),
        current_first.clone().into_arg(),
        current_second.clone().into_arg(),
        parameter.replacement_mask.clone().into_arg(),
        parameter.replacement_values.clone().into_arg(),
        parameter.next_parameter.clone().into_arg(),
        next_first.clone().into_arg(),
        next_second.clone().into_arg(),
        phase.tensor().clone().into_arg(),
    );
    phase.enqueue(client, batch, "optimizer reset parameter and moments");
    Ok(())
}
