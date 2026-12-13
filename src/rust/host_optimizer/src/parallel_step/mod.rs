//! Parallel slice-backed AdamW parameter and moment step over caller-owned scoped workers.

mod slice_execution;
#[cfg(test)]
mod when_parallel_step_is_applied_tests;

use crate::configuration::{OptimizerConfiguration, ParameterShapeDescriptor, ParameterShapePlan};
use kamerton_cryptography::is_lowercase_sha256_hex;

use super::age_transition::advance_ages;
use super::cohort_layout::CohortLayout;
use super::q8_codebook::authenticate_q8_codebooks;
use super::resident::{scale_count, uses_blockwise_q8};
use super::state_validation::validate_ages;
use super::step_range::{Q8_BLOCK_ELEMENTS, StepRangeContext};
use super::step_transition::allocate_values;
use super::{
    OptimizerFreezeSelection, OptimizerMomentKind, OptimizerMomentStorage,
    OptimizerMomentStorageKind, OptimizerParameterMomentState, OptimizerState, OptimizerStepError,
};
use slice_execution::{
    Binary32ParameterSplit, Q8ParameterSplit, Q8WriteView, WorkSlice, process_work_slice,
    split_binary32_parameter, split_q8_parameter,
};

// Derived: 4096 elements per worker (16 Q8 blocks / 16 KiB binary32 master payload) avoids
// thread-dispatch overhead on tiny models while saturating all workers on real networks without
// changing element arithmetic or rounding order.
const MINIMUM_PARALLEL_ELEMENTS: usize = 4096;

/// One scoped optimizer work slice submitted to a caller-owned worker executor.
pub type OptimizerParallelJob<'scope> = Box<dyn FnOnce() + Send + 'scope>;

/// Direct slice-backed inputs for a parallel AdamW optimizer step transition.
pub struct ParallelOptimizerStepInputs<'input> {
    /// Configuration-owned canonical parameter plan.
    pub plan: &'input ParameterShapePlan,
    /// Validated optimizer configuration.
    pub configuration: &'input OptimizerConfiguration,
    /// Authenticated incoming master generation identity.
    pub current_generation_id: &'input str,
    /// Immutable current master parameters in canonical GRAPH-001 order.
    pub current_parameters: &'input [&'input [f32]],
    /// Immutable current parameter gradients in canonical GRAPH-001 order.
    pub gradients: &'input [&'input [f32]],
    /// Immutable incoming optimizer state bound to `current_generation_id`.
    pub current_state: &'input OptimizerState,
    /// Explicit cohort freeze mask for this update.
    pub freeze_selection: &'input OptimizerFreezeSelection,
    /// Fresh lowercase SHA-256 generation identity for the adopted update.
    pub next_generation_id: String,
    /// Caller-owned maximum concurrent worker jobs (`>= 1`).
    pub worker_count: usize,
}

/// Completed next master parameters and optimizer state built atomically before adoption.
pub struct ParallelOptimizerStepOutput {
    /// Updated binary32 master parameter tensors in canonical GRAPH-001 order.
    pub next_parameters: Vec<Vec<f32>>,
    /// Updated optimizer state bound to `next_generation_id`.
    pub next_state: OptimizerState,
}

enum MomentOutputBuffer {
    Binary32 {
        first: Vec<f32>,
        second: Vec<f32>,
    },
    BlockwiseQ8 {
        first_codes: Vec<u8>,
        first_scales: Vec<f32>,
        second_codes: Vec<u8>,
        second_scales: Vec<f32>,
    },
}

struct AllocatedStepOutputs {
    next_parameters: Vec<Vec<f32>>,
    moment_buffers: Vec<MomentOutputBuffer>,
    total_elements: usize,
}

/// Executes an exact AdamW step transition across caller-supplied scoped workers.
///
/// Every parameter, gradient, and moment element is validated inline through the shared
/// per-range step core with identical arithmetic and rounding order to [`super::apply_step`];
/// outputs match single-threaded execution bitwise.
///
/// # Errors
/// Returns the first typed authority, state, freeze, numeric, allocation, or worker refusal.
pub fn apply_step_parallel<RunJobs>(
    inputs: ParallelOptimizerStepInputs<'_>,
    mut run_jobs: RunJobs,
) -> Result<ParallelOptimizerStepOutput, OptimizerStepError>
where
    RunJobs: FnMut(Vec<OptimizerParallelJob<'_>>) -> Result<(), OptimizerStepError>,
{
    let layout = validate_headers(&inputs)?;
    let next_ages = advance_ages(
        inputs.plan,
        inputs.configuration,
        inputs.current_state.cohort_ages(),
        inputs.freeze_selection,
    )?;
    validate_ages(inputs.plan, &next_ages)?;
    let descriptors = collect_descriptors(inputs.plan)?;
    let mut allocated = allocate_outputs(&inputs, &descriptors)?;
    let context = StepRangeContext {
        layout,
        configuration: inputs.configuration,
        next_ages: &next_ages,
        freeze_selection: inputs.freeze_selection,
    };
    let effective_workers = resolve_worker_count(inputs.worker_count, allocated.total_elements);
    let target_chunk = compute_target_chunk(allocated.total_elements, effective_workers);
    let slices = build_work_slices(
        &inputs,
        &descriptors,
        &mut allocated.next_parameters,
        &mut allocated.moment_buffers,
        target_chunk,
    )?;
    execute_slices(&context, slices, effective_workers, &mut run_jobs)?;
    let entries = assemble_entries(descriptors, allocated.moment_buffers)?;
    let next_state = OptimizerState::fresh(
        inputs.configuration.optimizer_variant(),
        entries,
        next_ages,
        inputs.next_generation_id,
    )
    .after_mutation(inputs.current_state);
    Ok(ParallelOptimizerStepOutput {
        next_parameters: allocated.next_parameters,
        next_state,
    })
}

fn validate_headers(
    inputs: &ParallelOptimizerStepInputs<'_>,
) -> Result<CohortLayout, OptimizerStepError> {
    if inputs.worker_count == 0 {
        return Err(OptimizerStepError::InvalidNumericDomain("worker count"));
    }
    inputs
        .current_state
        .require_mutation_compatibility(inputs.plan, inputs.configuration)?;
    let variant = inputs.configuration.optimizer_variant();
    if inputs.current_state.optimizer_variant() != variant {
        return Err(OptimizerStepError::OptimizerState(
            super::OptimizerStateCodecError::OptimizerVariantMismatch,
        ));
    }
    if !is_lowercase_sha256_hex(inputs.current_generation_id)
        || !is_lowercase_sha256_hex(&inputs.next_generation_id)
        || inputs.current_state.parameter_generation_id() != inputs.current_generation_id
        || inputs.next_generation_id == inputs.current_generation_id
    {
        return Err(OptimizerStepError::ParameterGenerationMismatch);
    }
    let count = usize::try_from(inputs.plan.parameter_count())
        .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    if inputs.current_parameters.len() != count
        || inputs.gradients.len() != count
        || inputs.current_state.parameter_states().len() != count
    {
        return Err(OptimizerStepError::InvalidNumericDomain("state inventory"));
    }
    let layout = CohortLayout::derive(inputs.plan)?;
    validate_ages(inputs.plan, inputs.current_state.cohort_ages())?;
    inputs.freeze_selection.require_layout(layout)?;
    Ok(layout)
}

fn collect_descriptors(
    plan: &ParameterShapePlan,
) -> Result<Vec<ParameterShapeDescriptor>, OptimizerStepError> {
    let count = usize::try_from(plan.parameter_count())
        .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    let mut descriptors = Vec::new();
    descriptors
        .try_reserve_exact(count)
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    for index in 0..plan.parameter_count() {
        descriptors.push(plan.descriptor(index)?);
    }
    Ok(descriptors)
}

fn allocate_outputs(
    inputs: &ParallelOptimizerStepInputs<'_>,
    descriptors: &[ParameterShapeDescriptor],
) -> Result<AllocatedStepOutputs, OptimizerStepError> {
    let variant = inputs.configuration.optimizer_variant();
    let mut next_parameters = Vec::new();
    let mut moment_buffers = Vec::new();
    next_parameters
        .try_reserve_exact(descriptors.len())
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    moment_buffers
        .try_reserve_exact(descriptors.len())
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    let mut requires_q8_codebooks = false;
    let mut total_elements = 0usize;
    for (index, descriptor) in descriptors.iter().enumerate() {
        let state = &inputs.current_state.parameter_states()[index];
        let elements = usize::try_from(descriptor.shape().element_count())
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        if state.canonical_name() != descriptor.canonical_name()
            || state.shape() != descriptor.shape()
            || inputs.current_parameters[index].len() != elements
            || inputs.gradients[index].len() != elements
        {
            return Err(OptimizerStepError::InvalidNumericDomain("state inventory"));
        }
        total_elements = total_elements
            .checked_add(elements)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        next_parameters.push(allocate_values(elements, 0.0_f32)?);
        let storage_kind = if uses_blockwise_q8(variant, descriptor) {
            requires_q8_codebooks = true;
            OptimizerMomentStorageKind::BlockwiseQ8
        } else {
            OptimizerMomentStorageKind::Binary32
        };
        moment_buffers.push(allocate_moment_buffer(
            state,
            descriptor,
            elements,
            storage_kind,
        )?);
    }
    if requires_q8_codebooks {
        authenticate_q8_codebooks()?;
    }
    Ok(AllocatedStepOutputs {
        next_parameters,
        moment_buffers,
        total_elements,
    })
}

fn validate_q8_moment_storage(
    moment: &OptimizerMomentStorage,
    kind: OptimizerMomentKind,
    elements: usize,
    scales: usize,
) -> Result<(), OptimizerStepError> {
    let valid = moment.storage_kind() == OptimizerMomentStorageKind::BlockwiseQ8
        && moment.blockwise_q8_moment_kind() == Some(kind)
        && moment.blockwise_q8_codes().map(<[u8]>::len) == Some(elements)
        && moment.blockwise_q8_scales().map(<[f32]>::len) == Some(scales);
    if !valid {
        return Err(OptimizerStepError::InvalidNumericDomain("q8 storage"));
    }
    Ok(())
}

fn allocate_moment_buffer(
    state: &OptimizerParameterMomentState,
    descriptor: &ParameterShapeDescriptor,
    elements: usize,
    storage_kind: OptimizerMomentStorageKind,
) -> Result<MomentOutputBuffer, OptimizerStepError> {
    let first = state.first_moment();
    let second = state.second_moment();
    match storage_kind {
        OptimizerMomentStorageKind::BlockwiseQ8 => {
            let scales = usize::try_from(scale_count(descriptor.shape().element_count()))
                .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
            validate_q8_moment_storage(first, OptimizerMomentKind::First, elements, scales)?;
            validate_q8_moment_storage(second, OptimizerMomentKind::Second, elements, scales)?;
            Ok(MomentOutputBuffer::BlockwiseQ8 {
                first_codes: allocate_values(elements, 0_u8)?,
                first_scales: allocate_values(scales, 0.0_f32)?,
                second_codes: allocate_values(elements, 0_u8)?,
                second_scales: allocate_values(scales, 0.0_f32)?,
            })
        }
        OptimizerMomentStorageKind::Binary32 => {
            let valid = first.storage_kind() == OptimizerMomentStorageKind::Binary32
                && second.storage_kind() == OptimizerMomentStorageKind::Binary32
                && first.binary32_values().map(<[f32]>::len) == Some(elements)
                && second.binary32_values().map(<[f32]>::len) == Some(elements);
            if !valid {
                return Err(OptimizerStepError::InvalidNumericDomain("fp32 storage"));
            }
            Ok(MomentOutputBuffer::Binary32 {
                first: allocate_values(elements, 0.0_f32)?,
                second: allocate_values(elements, 0.0_f32)?,
            })
        }
    }
}

fn resolve_worker_count(requested: usize, total_elements: usize) -> usize {
    if requested <= 1 || total_elements < MINIMUM_PARALLEL_ELEMENTS {
        return 1;
    }
    let affordable = (total_elements / MINIMUM_PARALLEL_ELEMENTS).max(1);
    requested.min(affordable)
}

fn compute_target_chunk(total_elements: usize, workers: usize) -> usize {
    total_elements
        .div_ceil(workers.max(1))
        .max(Q8_BLOCK_ELEMENTS)
        .next_multiple_of(Q8_BLOCK_ELEMENTS)
}

fn build_work_slices<'work>(
    inputs: &'work ParallelOptimizerStepInputs<'work>,
    descriptors: &'work [ParameterShapeDescriptor],
    next_parameters: &'work mut [Vec<f32>],
    moment_buffers: &'work mut [MomentOutputBuffer],
    target_chunk: usize,
) -> Result<Vec<WorkSlice<'work>>, OptimizerStepError> {
    let mut slices = Vec::new();
    for (index, ((descriptor, next_parameter), moment_buffer)) in descriptors
        .iter()
        .zip(next_parameters.iter_mut())
        .zip(moment_buffers.iter_mut())
        .enumerate()
    {
        let current_parameter = inputs.current_parameters[index];
        let gradient = inputs.gradients[index];
        let current_state = &inputs.current_state.parameter_states()[index];
        match moment_buffer {
            MomentOutputBuffer::Binary32 { first, second } => split_binary32_parameter(
                Binary32ParameterSplit {
                    descriptor,
                    current_parameters: current_parameter,
                    gradients: gradient,
                    current_state,
                    next_parameters: next_parameter,
                    next_first: first,
                    next_second: second,
                    target_chunk,
                },
                &mut slices,
            )?,
            MomentOutputBuffer::BlockwiseQ8 {
                first_codes,
                first_scales,
                second_codes,
                second_scales,
            } => split_q8_parameter(
                Q8ParameterSplit {
                    descriptor,
                    current_parameters: current_parameter,
                    gradients: gradient,
                    current_state,
                    next_parameters: next_parameter,
                    write: Q8WriteView {
                        first_codes,
                        first_scales,
                        second_codes,
                        second_scales,
                    },
                    target_chunk,
                },
                &mut slices,
            )?,
        }
    }
    Ok(slices)
}

fn execute_slices<'work, RunJobs>(
    context: &'work StepRangeContext<'work>,
    slices: Vec<WorkSlice<'work>>,
    effective_workers: usize,
    run_jobs: &mut RunJobs,
) -> Result<(), OptimizerStepError>
where
    RunJobs: FnMut(Vec<OptimizerParallelJob<'_>>) -> Result<(), OptimizerStepError>,
{
    if effective_workers <= 1 || slices.len() <= 1 {
        for slice in slices {
            process_work_slice(context, slice)?;
        }
        return Ok(());
    }
    let bucket_count = effective_workers.min(slices.len());
    let mut buckets: Vec<Vec<WorkSlice<'work>>> = (0..bucket_count).map(|_| Vec::new()).collect();
    let mut loads = vec![0usize; bucket_count];
    for slice in slices {
        let lightest = loads
            .iter()
            .enumerate()
            .min_by_key(|(_, load)| **load)
            .map_or(0, |(index, _)| index);
        loads[lightest] += slice.next_parameters.len();
        buckets[lightest].push(slice);
    }
    let mut results: Vec<Result<(), OptimizerStepError>> =
        (0..bucket_count).map(|_| Ok(())).collect();
    {
        let mut jobs: Vec<OptimizerParallelJob<'_>> = Vec::with_capacity(bucket_count);
        for (bucket, outcome) in buckets.into_iter().zip(results.iter_mut()) {
            jobs.push(Box::new(move || {
                for slice in bucket {
                    if let Err(error) = process_work_slice(context, slice) {
                        *outcome = Err(error);
                        return;
                    }
                }
            }));
        }
        run_jobs(jobs)?;
    }
    for outcome in results {
        outcome?;
    }
    Ok(())
}

fn assemble_entries(
    descriptors: Vec<ParameterShapeDescriptor>,
    moment_buffers: Vec<MomentOutputBuffer>,
) -> Result<Vec<OptimizerParameterMomentState>, OptimizerStepError> {
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(descriptors.len())
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    for (descriptor, buffer) in descriptors.into_iter().zip(moment_buffers) {
        let (first, second) = match buffer {
            MomentOutputBuffer::Binary32 { first, second } => (
                OptimizerMomentStorage::binary32(first),
                OptimizerMomentStorage::binary32(second),
            ),
            MomentOutputBuffer::BlockwiseQ8 {
                first_codes,
                first_scales,
                second_codes,
                second_scales,
            } => (
                OptimizerMomentStorage::blockwise_q8(
                    OptimizerMomentKind::First,
                    first_codes,
                    first_scales,
                ),
                OptimizerMomentStorage::blockwise_q8(
                    OptimizerMomentKind::Second,
                    second_codes,
                    second_scales,
                ),
            ),
        };
        entries.push(OptimizerParameterMomentState::new(
            descriptor, first, second,
        ));
    }
    Ok(entries)
}
