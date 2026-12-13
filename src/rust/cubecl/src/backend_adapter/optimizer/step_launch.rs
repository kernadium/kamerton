//! Host launch adapters for private resident optimizer candidates.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use super::phase_status::{PhaseStatus, StatusBatch, phase_geometry};
use super::step_kernel::{
    adamw32_step_kernel, advance_ages_kernel, q8_decode_kernel, q8_encode_kernel,
};
use crate::optimizer::OptimizerStepError;
use crate::optimizer::device_bindings::{
    AgeTensors, BinaryMomentTensors, COHORT_STRIDE_COLUMN, COHORT_STRIDE_IDENTITY,
    COHORT_STRIDE_ROW, CodebookTensors, ParameterCohortMapping, ParameterTensors, Q8MomentTensors,
};
use crate::optimizer::device_program::{self, Q8StateInputLaunch};
use crate::optimizer::transition_scalars::StepScalars;

const _: () = {
    assert!(COHORT_STRIDE_IDENTITY == device_program::COHORT_STRIDE_IDENTITY);
    assert!(COHORT_STRIDE_ROW == device_program::COHORT_STRIDE_ROW);
    assert!(COHORT_STRIDE_COLUMN == device_program::COHORT_STRIDE_COLUMN);
};

#[cfg(test)]
mod when_cohort_mapping_kernel_is_exercised_tests;
#[cfg(test)]
mod when_corrected_second_moment_overflows_tests;
#[cfg(all(test, feature = "hip"))]
mod when_hard_q8_cases_run_on_hip_tests;
#[cfg(test)]
mod when_q8_blocks_are_partitioned_tests;

pub(super) fn advance_ages(
    client: &Client,
    batch: &StatusBatch,
    tensors: AgeTensors<'_, TensorHandle>,
    scalars: &StepScalars,
) -> Result<(), OptimizerStepError> {
    let phase = PhaseStatus::new(client, tensors.current_first, "cohort-age transition")?;
    let geometry = phase.geometry();
    advance_ages_kernel::launch(
        client,
        CubeCount::Static(geometry.cube_count(), 1, 1),
        CubeDim::new_1d(geometry.resolved_width()),
        tensors.current_first.clone().into_arg(),
        tensors.current_second.clone().into_arg(),
        tensors.current_update_count.clone().into_arg(),
        tensors.active_cohorts.clone().into_arg(),
        tensors.next_first.clone().into_arg(),
        tensors.next_second.clone().into_arg(),
        tensors.next_update_count.clone().into_arg(),
        phase.tensor().clone().into_arg(),
        scalars.beta_one,
        scalars.beta_two,
    );
    phase.enqueue(client, batch, "cohort-age transition");
    Ok(())
}

pub(super) fn apply_binary32(
    client: &Client,
    batch: &StatusBatch,
    parameter: ParameterTensors<'_, TensorHandle>,
    moments: BinaryMomentTensors<'_, TensorHandle>,
    scalars: &StepScalars,
    apply_decay: u32,
    operation: &'static str,
) -> Result<(), OptimizerStepError> {
    let phase = PhaseStatus::new(client, parameter.parameter, operation)?;
    let geometry = phase.geometry();
    adamw32_step_kernel::launch(
        client,
        CubeCount::Static(geometry.cube_count(), 1, 1),
        CubeDim::new_1d(geometry.resolved_width()),
        parameter.parameter.clone().into_arg(),
        parameter.gradient.clone().into_arg(),
        moments.current_first.clone().into_arg(),
        moments.current_second.clone().into_arg(),
        parameter.active_cohorts.clone().into_arg(),
        parameter.next_first_products.clone().into_arg(),
        parameter.next_second_products.clone().into_arg(),
        parameter.next_parameter.clone().into_arg(),
        moments.next_first.clone().into_arg(),
        moments.next_second.clone().into_arg(),
        phase.tensor().clone().into_arg(),
        parameter.cohort_mapping.base_cohort,
        parameter.cohort_mapping.stride_mode,
        parameter.cohort_mapping.stride_divisor,
        scalars.learning_rate,
        scalars.beta_one,
        scalars.beta_two,
        scalars.epsilon,
        scalars.weight_decay,
        apply_decay,
    );
    phase.enqueue(client, batch, operation);
    Ok(())
}

pub(super) struct Q8CodecLaunch<'a> {
    pub(super) current_first_codes: &'a TensorHandle,
    pub(super) current_first_scales: &'a TensorHandle,
    pub(super) current_second_codes: &'a TensorHandle,
    pub(super) current_second_scales: &'a TensorHandle,
    pub(super) cohort_mapping: ParameterCohortMapping,
    pub(super) cohorts: &'a TensorHandle,
    pub(super) decoded_first: &'a TensorHandle,
    pub(super) decoded_second: &'a TensorHandle,
    pub(super) next_first: &'a TensorHandle,
    pub(super) next_second: &'a TensorHandle,
    pub(super) next_first_codes: &'a TensorHandle,
    pub(super) next_first_scales: &'a TensorHandle,
    pub(super) next_second_codes: &'a TensorHandle,
    pub(super) next_second_scales: &'a TensorHandle,
    pub(super) changed_blocks: &'a TensorHandle,
}

fn q8_state_input(
    tensors: &Q8CodecLaunch<'_>,
    codebooks: &CodebookTensors<TensorHandle>,
) -> Q8StateInputLaunch {
    Q8StateInputLaunch::new(
        tensors.current_first_codes.clone().into_arg(),
        tensors.current_first_scales.clone().into_arg(),
        tensors.current_second_codes.clone().into_arg(),
        tensors.current_second_scales.clone().into_arg(),
        codebooks.signed.clone().into_arg(),
        codebooks.unsigned.clone().into_arg(),
    )
}

pub(super) fn launch_q8_decode(
    client: &Client,
    batch: &StatusBatch,
    tensors: &Q8CodecLaunch<'_>,
    codebooks: &CodebookTensors<TensorHandle>,
    operation: &'static str,
) -> Result<(), OptimizerStepError> {
    let phase = PhaseStatus::new(client, tensors.current_first_scales, operation)?;
    let geometry = phase.geometry();
    q8_decode_kernel::launch(
        client,
        CubeCount::Static(geometry.cube_count(), 1, 1),
        CubeDim::new_1d(geometry.resolved_width()),
        q8_state_input(tensors, codebooks),
        tensors.cohorts.clone().into_arg(),
        tensors.decoded_first.clone().into_arg(),
        tensors.decoded_second.clone().into_arg(),
        tensors.changed_blocks.clone().into_arg(),
        phase.tensor().clone().into_arg(),
        tensors.cohort_mapping.base_cohort,
        tensors.cohort_mapping.stride_mode,
        tensors.cohort_mapping.stride_divisor,
    );
    phase.enqueue(client, batch, operation);
    Ok(())
}

pub(super) fn launch_q8_encode(
    client: &Client,
    tensors: &Q8CodecLaunch<'_>,
    codebooks: &CodebookTensors<TensorHandle>,
    operation: &'static str,
) -> Result<(), OptimizerStepError> {
    let geometry = phase_geometry(client, tensors.current_first_scales.shape()[0], operation)?;
    q8_encode_kernel::launch(
        client,
        CubeCount::Static(geometry.cube_count(), 1, 1),
        CubeDim::new_1d(geometry.resolved_width()),
        tensors.next_first.clone().into_arg(),
        tensors.next_second.clone().into_arg(),
        q8_state_input(tensors, codebooks),
        tensors.changed_blocks.clone().into_arg(),
        tensors.next_first_codes.clone().into_arg(),
        tensors.next_first_scales.clone().into_arg(),
        tensors.next_second_codes.clone().into_arg(),
        tensors.next_second_scales.clone().into_arg(),
    );
    Ok(())
}

pub(super) fn apply_q8(
    client: &Client,
    batch: &StatusBatch,
    parameter: ParameterTensors<'_, TensorHandle>,
    moments: Q8MomentTensors<'_, TensorHandle>,
    codebooks: &CodebookTensors<TensorHandle>,
    scalars: &StepScalars,
    apply_decay: u32,
) -> Result<(), OptimizerStepError> {
    let codec = Q8CodecLaunch {
        current_first_codes: moments.current_first_codes,
        current_first_scales: moments.current_first_scales,
        current_second_codes: moments.current_second_codes,
        current_second_scales: moments.current_second_scales,
        cohort_mapping: parameter.cohort_mapping,
        cohorts: parameter.active_cohorts,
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
    launch_q8_decode(client, batch, &codec, codebooks, "q8 representation decode")?;
    // The decoded q8 moments use the same typed AdamW32 transition as binary32 state.
    apply_binary32(
        client,
        batch,
        parameter,
        BinaryMomentTensors {
            current_first: moments.decoded_first,
            current_second: moments.decoded_second,
            next_first: moments.next_first,
            next_second: moments.next_second,
        },
        scalars,
        apply_decay,
        "q8 AdamW transition",
    )?;
    launch_q8_encode(client, &codec, codebooks, "q8 canonical re-encode")
}

pub(super) fn upload_unsigned8(client: &Client, values: &[u8]) -> TensorHandle {
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    TensorHandle::new_contiguous(
        vec![values.len()],
        client.create_from_slice(values),
        u8::elem_type_native(),
    )
}

#[cfg(test)]
pub(super) fn upload_unsigned64(client: &Client, values: &[u64]) -> TensorHandle {
    crate::transfer_observation::host_upload();
    TensorHandle::new_contiguous(
        vec![values.len()],
        client.create_from_slice(u64::as_bytes(values)),
        u64::elem_type_native(),
    )
}

pub(super) fn upload_binary32(client: &Client, values: &[f32]) -> TensorHandle {
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    TensorHandle::new_contiguous(
        vec![values.len()],
        client.create_from_slice(f32::as_bytes(values)),
        f32::elem_type_native(),
    )
}
