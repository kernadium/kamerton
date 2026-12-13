//! Host-owned authentication and assembly of one complete resident optimizer candidate.

use kamerton_configuration::{AdmittedConfiguration, ParameterShapeDescriptor};
use kamerton_host_optimizer::resident::{ResidentCohortAgeState, uses_weight_decay};

use super::{
    OptimizerAgeTransitionReceipt, OptimizerAgeTransitionRequest,
    OptimizerBinary32TransitionReceipt, OptimizerBinary32TransitionRequest,
    OptimizerBlockwiseQ8MomentState, OptimizerCohortAgeState, OptimizerGradientSource,
    OptimizerMomentState, OptimizerParameterMomentState, OptimizerParameterSource,
    OptimizerQ8TransitionReceipt, OptimizerQ8TransitionRequest, OptimizerState,
    OptimizerStateTensor, OptimizerStepDevicePort, OptimizerStepError, OptimizerStepPlan,
    authenticate_step,
};

mod codebooks;
mod gating;
use codebooks::authenticate_codebooks_if_required;
use gating::TransitionMoments;

/// One fresh parameter allocation and its exact canonical descriptor.
#[derive(Debug)]
pub struct OptimizerParameterStepCandidate<Allocation> {
    descriptor: ParameterShapeDescriptor,
    allocation: Allocation,
}

impl<Allocation> OptimizerParameterStepCandidate<Allocation> {
    /// Returns the exact GRAPH-001 parameter descriptor.
    #[must_use]
    pub const fn descriptor(&self) -> &ParameterShapeDescriptor {
        &self.descriptor
    }

    /// Returns an immutable borrow of the fresh adapter-owned allocation.
    #[must_use]
    pub const fn allocation(&self) -> &Allocation {
        &self.allocation
    }

    pub(crate) fn into_parts(self) -> (ParameterShapeDescriptor, Allocation) {
        (self.descriptor, self.allocation)
    }
}

/// Complete private parameter-and-optimizer-state result of one all-active rust_burn update.
#[derive(Debug)]
pub struct OptimizerStepCandidate<Allocation> {
    parameters: Box<[OptimizerParameterStepCandidate<Allocation>]>,
    optimizer_state: OptimizerState<Allocation>,
    configuration_sha256: String,
    source_parameter_generation_id: String,
    batch_identity: String,
}

impl<Allocation> OptimizerStepCandidate<Allocation> {
    /// Returns every fresh parameter in canonical GRAPH-001 order.
    #[must_use]
    pub fn parameters(&self) -> &[OptimizerParameterStepCandidate<Allocation>] {
        &self.parameters
    }

    /// Returns the complete fresh optimizer state bound to the candidate generation.
    #[must_use]
    pub const fn optimizer_state(&self) -> &OptimizerState<Allocation> {
        &self.optimizer_state
    }

    /// Returns the exact authenticated configuration identity consumed by this step.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the exact parameter generation from which this candidate was computed.
    #[must_use]
    pub fn source_parameter_generation_id(&self) -> &str {
        &self.source_parameter_generation_id
    }

    /// Returns the caller-authenticated input-plus-target identity consumed by this step.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.batch_identity
    }

    /// Returns the rust_burn-local generation shared by parameters and optimizer state.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        self.optimizer_state.parameter_generation_id()
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        Box<[OptimizerParameterStepCandidate<Allocation>]>,
        OptimizerState<Allocation>,
        String,
    ) {
        (self.parameters, self.optimizer_state, self.batch_identity)
    }
}

struct ParameterTransition<Allocation, Status> {
    parameter: OptimizerParameterStepCandidate<Allocation>,
    moments: TransitionMoments<Allocation>,
    status: Status,
}

type AuthenticatedQ8Codebooks = ([f32; 256], [f32; 256]);

/// Fallible storage for the complete parameter transition, reserved before its first write.
struct TransitionStorage<Allocation, Status> {
    statuses: Vec<Status>,
    parameters: Vec<OptimizerParameterStepCandidate<Allocation>>,
    moments: Vec<TransitionMoments<Allocation>>,
    states: Vec<OptimizerParameterMomentState<Allocation>>,
}

impl<Allocation, Status> TransitionStorage<Allocation, Status> {
    fn reserve(capacity: usize) -> Result<Self, OptimizerStepError> {
        let mut result = Self {
            statuses: Vec::new(),
            parameters: Vec::new(),
            moments: Vec::new(),
            states: Vec::new(),
        };
        let status_capacity = capacity
            .checked_add(1)
            .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
        result
            .statuses
            .try_reserve_exact(status_capacity)
            .map_err(|_error| OptimizerStepError::AllocationFailed)?;
        result
            .parameters
            .try_reserve_exact(capacity)
            .map_err(|_error| OptimizerStepError::AllocationFailed)?;
        result
            .moments
            .try_reserve_exact(capacity)
            .map_err(|_error| OptimizerStepError::AllocationFailed)?;
        result
            .states
            .try_reserve_exact(capacity)
            .map_err(|_error| OptimizerStepError::AllocationFailed)?;
        Ok(result)
    }
}

/// Executes one all-active candidate without adopting it into an engine or runner.
pub(crate) fn apply_step<ParameterSource, GradientSource, Port>(
    configuration: &AdmittedConfiguration,
    parameter_source: &ParameterSource,
    gradients: &GradientSource,
    state: &OptimizerState<Port::Allocation>,
    port: &Port,
    freeze: Option<&super::OptimizerFreezeSelection>,
) -> Result<OptimizerStepCandidate<Port::Allocation>, OptimizerStepError>
where
    ParameterSource: OptimizerParameterSource + ?Sized,
    GradientSource: OptimizerGradientSource + ?Sized,
    Port: OptimizerStepDevicePort,
{
    let authority = port.authority()?;
    let plan = authenticate_step(
        configuration,
        parameter_source,
        gradients,
        state,
        &authority,
        freeze,
    )?;
    let age_receipt = transition_ages(&plan, state, port)?;
    let mut age_allocations = (
        age_receipt.first_beta_product,
        age_receipt.second_beta_product,
        age_receipt.update_count,
    );
    let capacity = usize::try_from(plan.parameter_count())
        .map_err(|_error| OptimizerStepError::ExtentUnrepresentable)?;
    let mut storage = TransitionStorage::reserve(capacity)?;
    storage.statuses.push(age_receipt.status);
    let codebooks = authenticate_codebooks_if_required(state)?;
    for index in 0..capacity {
        let descriptor = plan.descriptor(
            u64::try_from(index).map_err(|_error| OptimizerStepError::ExtentUnrepresentable)?,
        )?;
        let current = state
            .parameter_states()
            .get(index)
            .ok_or(OptimizerStepError::InventoryMismatch)?;
        let transition = transition_parameter(
            index,
            descriptor,
            current,
            (&age_allocations.0, &age_allocations.1),
            codebooks.as_ref(),
            &plan,
            port,
        )?;
        storage.statuses.push(transition.status);
        storage.parameters.push(transition.parameter);
        storage.moments.push(transition.moments);
    }
    let status = gating::gate_candidates(port, state, &mut storage, &mut age_allocations)?;
    let ages = assemble_ages(state, age_allocations, plan.next_update_count());
    port.complete(
        Box::new([status]),
        ages.update_count().allocation(),
        plan.next_update_count(),
    )?;
    authenticate_unchanged_sources(
        configuration,
        parameter_source,
        gradients,
        state,
        port,
        &plan,
    )?;
    Ok(assemble_candidate(
        plan,
        storage.parameters,
        storage.states,
        ages,
    ))
}

fn assemble_candidate<Allocation>(
    plan: OptimizerStepPlan,
    parameters: Vec<OptimizerParameterStepCandidate<Allocation>>,
    states: Vec<OptimizerParameterMomentState<Allocation>>,
    ages: OptimizerCohortAgeState<Allocation>,
) -> OptimizerStepCandidate<Allocation> {
    let optimizer_variant = plan.optimizer_variant();
    let (configuration_sha256, source_parameter_generation_id, generation, batch_identity) =
        plan.into_candidate_authority();
    OptimizerStepCandidate {
        parameters: parameters.into_boxed_slice(),
        optimizer_state: OptimizerState::new(
            optimizer_variant,
            states.into_boxed_slice(),
            ages,
            generation,
        ),
        configuration_sha256,
        source_parameter_generation_id,
        batch_identity,
    }
}

fn transition_ages<Port: OptimizerStepDevicePort>(
    plan: &OptimizerStepPlan,
    state: &OptimizerState<Port::Allocation>,
    port: &Port,
) -> Result<OptimizerAgeTransitionReceipt<Port::Allocation, Port::Status>, OptimizerStepError> {
    let ages = state.cohort_ages();
    port.advance_ages(OptimizerAgeTransitionRequest {
        current_first: ages.first_beta_product().allocation(),
        current_second: ages.second_beta_product().allocation(),
        current_count: ages.update_count().allocation(),
        expected_count: ages.update_count_value(),
        scalars: plan.scalars(),
        active_cohorts: plan.active_mask(),
    })
}

fn transition_parameter<Port: OptimizerStepDevicePort>(
    index: usize,
    descriptor: ParameterShapeDescriptor,
    current: &OptimizerParameterMomentState<Port::Allocation>,
    age_products: (&Port::Allocation, &Port::Allocation),
    codebooks: Option<&([f32; 256], [f32; 256])>,
    plan: &OptimizerStepPlan,
    port: &Port,
) -> Result<ParameterTransition<Port::Allocation, Port::Status>, OptimizerStepError> {
    let decayable = uses_weight_decay(&descriptor);
    let cohort = plan.cohort_slice(&descriptor)?;
    match (current.first_moment(), current.second_moment()) {
        (OptimizerMomentState::Binary32(first), OptimizerMomentState::Binary32(second)) => {
            let request = OptimizerBinary32TransitionRequest {
                parameter_index: index,
                current_first: first.allocation(),
                current_second: second.allocation(),
                next_first_products: age_products.0,
                next_second_products: age_products.1,
                cohort,
                scalars: plan.scalars(),
                decayable,
                active_cohorts: plan.active_mask(),
            };
            let receipt = match descriptor.shape().dimensions() {
                [_] => port.apply_binary32_rank_one(request)?,
                [_, _] => port.apply_binary32_rank_two(request)?,
                _ => return Err(OptimizerStepError::InventoryMismatch),
            };
            Ok(assemble_binary32(descriptor, first, second, receipt))
        }
        (OptimizerMomentState::BlockwiseQ8(first), OptimizerMomentState::BlockwiseQ8(second)) => {
            let (signed, unsigned) = codebooks.ok_or(OptimizerStepError::InventoryMismatch)?;
            let receipt = port.apply_q8_rank_two(OptimizerQ8TransitionRequest {
                parameter_index: index,
                current_first_code: first.moment_code().allocation(),
                current_first_scale: first.moment_scale().allocation(),
                current_second_code: second.moment_code().allocation(),
                current_second_scale: second.moment_scale().allocation(),
                next_first_products: age_products.0,
                next_second_products: age_products.1,
                signed_codebook: signed,
                unsigned_codebook: unsigned,
                cohort,
                scalars: plan.scalars(),
                decayable,
                active_cohorts: plan.active_mask(),
            })?;
            Ok(assemble_q8(descriptor, first, second, receipt))
        }
        _ => Err(OptimizerStepError::InventoryMismatch),
    }
}

fn assemble_binary32<Allocation, Status>(
    descriptor: ParameterShapeDescriptor,
    first: &OptimizerStateTensor<Allocation>,
    second: &OptimizerStateTensor<Allocation>,
    receipt: OptimizerBinary32TransitionReceipt<Allocation, Status>,
) -> ParameterTransition<Allocation, Status> {
    ParameterTransition {
        parameter: OptimizerParameterStepCandidate {
            descriptor,
            allocation: receipt.parameter,
        },
        moments: TransitionMoments::Binary32 {
            first_descriptor: first.descriptor().clone(),
            first_allocation: receipt.first_moment,
            second_descriptor: second.descriptor().clone(),
            second_allocation: receipt.second_moment,
        },
        status: receipt.status,
    }
}

fn assemble_q8<Allocation, Status>(
    descriptor: ParameterShapeDescriptor,
    first: &OptimizerBlockwiseQ8MomentState<Allocation>,
    second: &OptimizerBlockwiseQ8MomentState<Allocation>,
    receipt: OptimizerQ8TransitionReceipt<Allocation, Status>,
) -> ParameterTransition<Allocation, Status> {
    ParameterTransition {
        parameter: OptimizerParameterStepCandidate {
            descriptor,
            allocation: receipt.parameter,
        },
        moments: TransitionMoments::BlockwiseQ8 {
            first_code_descriptor: first.moment_code().descriptor().clone(),
            first_code: receipt.first_code,
            first_scale_descriptor: first.moment_scale().descriptor().clone(),
            first_scale: receipt.first_scale,
            second_code_descriptor: second.moment_code().descriptor().clone(),
            second_code: receipt.second_code,
            second_scale_descriptor: second.moment_scale().descriptor().clone(),
            second_scale: receipt.second_scale,
        },
        status: receipt.status,
    }
}

fn assemble_ages<Allocation>(
    state: &OptimizerState<Allocation>,
    allocations: (Allocation, Allocation, Allocation),
    update_count: u64,
) -> OptimizerCohortAgeState<Allocation> {
    let current = state.cohort_ages();
    OptimizerCohortAgeState::new(
        ResidentCohortAgeState::new(
            current.cohort_count(),
            OptimizerStateTensor::new(
                current.first_beta_product().descriptor().clone(),
                allocations.0,
            ),
            OptimizerStateTensor::new(
                current.second_beta_product().descriptor().clone(),
                allocations.1,
            ),
            OptimizerStateTensor::new(current.update_count().descriptor().clone(), allocations.2),
        ),
        update_count,
    )
}

fn authenticate_unchanged_sources<ParameterSource, GradientSource, Port>(
    configuration: &AdmittedConfiguration,
    parameters: &ParameterSource,
    gradients: &GradientSource,
    state: &OptimizerState<Port::Allocation>,
    port: &Port,
    expected: &OptimizerStepPlan,
) -> Result<(), OptimizerStepError>
where
    ParameterSource: OptimizerParameterSource + ?Sized,
    GradientSource: OptimizerGradientSource + ?Sized,
    Port: OptimizerStepDevicePort,
{
    let authority = port.authority()?;
    let observed = authenticate_step(
        configuration,
        parameters,
        gradients,
        state,
        &authority,
        expected.freeze(),
    )?;
    if observed.next_update_count() != expected.next_update_count()
        || observed.next_parameter_generation_id() != expected.next_parameter_generation_id()
        || observed.batch_identity() != expected.batch_identity()
    {
        return Err(OptimizerStepError::AuthorityMismatch);
    }
    Ok(())
}
