//! Focused optimizer-step fixtures and consumer-owned test ports.

use std::cell::Cell;
use std::error::Error;
use std::rc::Rc;

use crate::configuration::{OptimizerConfiguration, OptimizerVariant, ParameterShapePlan};

use super::reset_test_support::{GENERATION_ONE, GENERATION_ZERO, OwnedParameterSource};
use super::{
    OptimizerFreezeSelection, OptimizerGradientDescriptor, OptimizerGradientSource,
    OptimizerGradientSourceError, OptimizerMomentKind, OptimizerMomentStorage,
    OptimizerMomentStorageKind, OptimizerParameterMomentState, OptimizerParameterSource,
    OptimizerParameterUpdateError, OptimizerParameterUpdateTransaction, OptimizerState,
    OptimizerStepCandidate, OptimizerStepError, OptimizerStepRequest, UpdateCohortAgeState,
    apply_step, create_state, encode_q8_moment_block,
};

pub(super) const Q8_BLOCK_SIZE: usize = 256;
pub(super) const HYBRID_WIDTH: usize = 64;

pub(super) struct OwnedGradientSource {
    descriptors: Vec<OptimizerGradientDescriptor>,
    values: Vec<Vec<f32>>,
    source_generation: String,
    generation_observations: Cell<u64>,
    change_generation_after_authentication: Cell<bool>,
    underfill: Cell<bool>,
}

impl OwnedGradientSource {
    pub(crate) fn zeroed(
        plan: &ParameterShapePlan,
        generation: &str,
    ) -> Result<Self, Box<dyn Error>> {
        let mut descriptors = Vec::new();
        let mut values = Vec::new();
        for index in 0..plan.parameter_count() {
            let descriptor = plan.descriptor(index)?;
            descriptors.push(OptimizerGradientDescriptor::new(
                descriptor.canonical_name().to_owned(),
                descriptor.shape().clone(),
            ));
            values.push(vec![
                0.0;
                usize::try_from(descriptor.shape().element_count())?
            ]);
        }
        Ok(Self {
            descriptors,
            values,
            source_generation: generation.to_owned(),
            generation_observations: Cell::new(0),
            change_generation_after_authentication: Cell::new(false),
            underfill: Cell::new(false),
        })
    }

    pub(crate) fn write_tensor(
        &mut self,
        parameter_index: usize,
        values: &[f32],
    ) -> Result<(), OptimizerGradientSourceError> {
        let slot = self
            .values
            .get_mut(parameter_index)
            .ok_or(OptimizerGradientSourceError)?;
        if slot.len() != values.len() {
            return Err(OptimizerGradientSourceError);
        }
        slot.copy_from_slice(values);
        Ok(())
    }

    pub(super) fn set_value(
        &mut self,
        parameter_index: usize,
        element_index: usize,
        value: f32,
    ) -> Result<(), OptimizerGradientSourceError> {
        *self
            .values
            .get_mut(parameter_index)
            .and_then(|values| values.get_mut(element_index))
            .ok_or(OptimizerGradientSourceError)? = value;
        Ok(())
    }

    pub(super) fn set_underfill(&self, value: bool) {
        self.underfill.set(value);
    }

    pub(super) fn set_generation_changes_after_authentication(&self) {
        self.generation_observations.set(0);
        self.change_generation_after_authentication.set(true);
    }
}

impl OptimizerGradientSource for OwnedGradientSource {
    fn gradient_count(&self) -> Result<u64, OptimizerGradientSourceError> {
        u64::try_from(self.descriptors.len()).map_err(|_| OptimizerGradientSourceError)
    }

    fn source_parameter_generation_id(&self) -> Result<String, OptimizerGradientSourceError> {
        let observation = self.generation_observations.get();
        self.generation_observations.set(observation + 1);
        if self.change_generation_after_authentication.get() && observation >= 2 {
            return Ok(GENERATION_ONE.to_owned());
        }
        Ok(self.source_generation.clone())
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerGradientDescriptor, OptimizerGradientSourceError> {
        self.descriptors
            .get(usize::try_from(index).map_err(|_| OptimizerGradientSourceError)?)
            .cloned()
            .ok_or(OptimizerGradientSourceError)
    }

    fn copy_gradient_block(
        &self,
        gradient_index: u64,
        element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), OptimizerGradientSourceError> {
        let values = self
            .values
            .get(usize::try_from(gradient_index).map_err(|_| OptimizerGradientSourceError)?)
            .ok_or(OptimizerGradientSourceError)?;
        let start = usize::try_from(element_offset).map_err(|_| OptimizerGradientSourceError)?;
        let requested_stop = start
            .checked_add(destination.len())
            .ok_or(OptimizerGradientSourceError)?;
        let copied_stop = if self.underfill.get() && !destination.is_empty() {
            requested_stop - 1
        } else {
            requested_stop
        };
        let copied = values
            .get(start..copied_stop)
            .ok_or(OptimizerGradientSourceError)?;
        destination[..copied.len()].copy_from_slice(copied);
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct TransactionFault {
    pub(super) fail_parameter: Option<u64>,
    pub(super) fail_completion: bool,
    pub(super) retain_source_generation: bool,
}

pub(super) struct StepTransaction {
    candidate: OwnedParameterSource,
    source_generation: String,
    fault: TransactionFault,
    writes: Rc<Cell<usize>>,
    completions: Rc<Cell<usize>>,
}

impl StepTransaction {
    pub(super) fn new(
        source: &OwnedParameterSource,
        source_generation: &str,
        fault: TransactionFault,
        writes: Rc<Cell<usize>>,
        completions: Rc<Cell<usize>>,
    ) -> Self {
        Self {
            candidate: source.clone(),
            source_generation: source_generation.to_owned(),
            fault,
            writes,
            completions,
        }
    }
}

impl OptimizerParameterUpdateTransaction for StepTransaction {
    fn source_parameter_generation_id(&self) -> &str {
        &self.source_generation
    }

    fn write_parameter_block(
        &mut self,
        parameter_index: u64,
        element_offset: u64,
        values: &[f32],
    ) -> Result<(), OptimizerParameterUpdateError> {
        self.writes.set(self.writes.get() + 1);
        if self.fault.fail_parameter == Some(parameter_index) {
            return Err(OptimizerParameterUpdateError);
        }
        self.candidate
            .write_block(parameter_index, element_offset, values)
    }

    fn complete(
        mut self: Box<Self>,
    ) -> Result<Box<dyn OptimizerParameterSource>, OptimizerParameterUpdateError> {
        self.completions.set(self.completions.get() + 1);
        if self.fault.fail_completion {
            return Err(OptimizerParameterUpdateError);
        }
        self.candidate
            .set_generation(if self.fault.retain_source_generation {
                &self.source_generation
            } else {
                GENERATION_ONE
            });
        Ok(Box::new(self.candidate))
    }
}

pub(super) struct StepFixture {
    pub(super) plan: ParameterShapePlan,
    pub(super) configuration: OptimizerConfiguration,
    pub(super) parameters: OwnedParameterSource,
    pub(super) gradients: OwnedGradientSource,
    pub(super) state: OptimizerState,
}

impl StepFixture {
    pub(super) fn adamw32(first_gradient: f32) -> Result<Self, Box<dyn Error>> {
        Self::new(OptimizerVariant::AdamW32, 2, 3, 0, first_gradient, false)
    }

    pub(super) fn hybrid(
        gradient_element: usize,
        gradient_value: f32,
        seed_nonfresh: bool,
    ) -> Result<Self, Box<dyn Error>> {
        Self::new(
            OptimizerVariant::HybridBlockwiseAdamW8Bit,
            HYBRID_WIDTH,
            1,
            gradient_element,
            gradient_value,
            seed_nonfresh,
        )
    }

    fn new(
        variant: OptimizerVariant,
        width: usize,
        intermediate: usize,
        gradient_element: usize,
        gradient_value: f32,
        seed_nonfresh: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let width = i32::try_from(width)?;
        let model = crate::test_support::model_configuration(
            width,
            width,
            i32::try_from(intermediate)?,
            1,
            1,
            false,
        )?;
        let plan = ParameterShapePlan::new(&model);
        let mut parameters = OwnedParameterSource::zeroed(&plan, GENERATION_ZERO)?;
        parameters.set_value(0, 0, 1.0)?;
        let mut gradients = OwnedGradientSource::zeroed(&plan, GENERATION_ZERO)?;
        gradients.set_value(0, gradient_element, gradient_value)?;
        let configuration = OptimizerConfiguration::new(variant, 0.01, 0.9, 0.999, 1.0e-8, 0.1)?;
        let fresh = create_state(&configuration, &plan, &parameters)?;
        let state = if seed_nonfresh {
            seed_q8_state(&plan, fresh)?
        } else {
            fresh
        };
        Ok(Self {
            plan,
            configuration,
            parameters,
            gradients,
            state,
        })
    }

    pub(super) fn freeze(
        &self,
        ordinals: &[u64],
    ) -> Result<OptimizerFreezeSelection, OptimizerStepError> {
        OptimizerFreezeSelection::new(&self.plan, ordinals)
    }

    pub(super) fn all_frozen(&self) -> Result<OptimizerFreezeSelection, OptimizerStepError> {
        let count = u64::try_from(self.state.cohort_ages().first_beta_product().len())
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        OptimizerFreezeSelection::new(&self.plan, &(0..count).collect::<Vec<_>>())
    }

    pub(super) fn apply(
        &self,
        state: &OptimizerState,
        freeze: &OptimizerFreezeSelection,
        source_generation: &str,
        fault: TransactionFault,
        writes: Rc<Cell<usize>>,
        completions: Rc<Cell<usize>>,
    ) -> Result<OptimizerStepCandidate, OptimizerStepError> {
        apply_step(
            &self.plan,
            &self.configuration,
            OptimizerStepRequest::new(&self.parameters, &self.gradients, state, freeze),
            Box::new(StepTransaction::new(
                &self.parameters,
                source_generation,
                fault,
                writes,
                completions,
            )),
        )
    }
}

pub(super) fn state_with_update_count(
    plan: &ParameterShapePlan,
    state: &OptimizerState,
    update_count: u64,
) -> Result<OptimizerState, Box<dyn Error>> {
    Ok(OptimizerState::fresh(
        state.optimizer_variant(),
        clone_entries(plan, state)?,
        UpdateCohortAgeState::from_persisted(
            state.cohort_ages().first_beta_product().to_vec(),
            state.cohort_ages().second_beta_product().to_vec(),
            update_count,
        ),
        state.parameter_generation_id().to_owned(),
    ))
}

fn seed_q8_state(
    plan: &ParameterShapePlan,
    state: OptimizerState,
) -> Result<OptimizerState, Box<dyn Error>> {
    let mut entries = clone_entries(plan, &state)?;
    let element_count = usize::try_from(plan.descriptor(0)?.shape().element_count())?;
    let mut first = vec![0.0_f32; element_count];
    let mut second = vec![0.0_f32; element_count];
    first[0] = 0.25;
    first[1] = 0.125;
    first[HYBRID_WIDTH] = 0.03125;
    first[HYBRID_WIDTH + 1] = -0.0625;
    second[0] = 0.000_976_562_5;
    second[1] = 0.000_488_281_25;
    second[HYBRID_WIDTH] = 0.000_244_140_63;
    entries[0] = OptimizerParameterMomentState::new(
        plan.descriptor(0)?,
        encode_moment(OptimizerMomentKind::First, &first)?,
        encode_moment(OptimizerMomentKind::Second, &second)?,
    );
    Ok(OptimizerState::fresh(
        state.optimizer_variant(),
        entries,
        UpdateCohortAgeState::from_persisted(
            state.cohort_ages().first_beta_product().to_vec(),
            state.cohort_ages().second_beta_product().to_vec(),
            state.cohort_ages().update_count(),
        ),
        state.parameter_generation_id().to_owned(),
    ))
}

pub(crate) fn clone_entries(
    plan: &ParameterShapePlan,
    state: &OptimizerState,
) -> Result<Vec<OptimizerParameterMomentState>, Box<dyn Error>> {
    let mut entries = Vec::new();
    for (index, current) in state.parameter_states().iter().enumerate() {
        entries.push(OptimizerParameterMomentState::new(
            plan.descriptor(u64::try_from(index)?)?,
            clone_moment(current.first_moment())?,
            clone_moment(current.second_moment())?,
        ));
    }
    Ok(entries)
}

fn clone_moment(
    current: &OptimizerMomentStorage,
) -> Result<OptimizerMomentStorage, Box<dyn Error>> {
    match current.storage_kind() {
        OptimizerMomentStorageKind::Binary32 => Ok(OptimizerMomentStorage::binary32(
            current.binary32_values().ok_or("binary32")?.to_vec(),
        )),
        OptimizerMomentStorageKind::BlockwiseQ8 => Ok(OptimizerMomentStorage::blockwise_q8(
            current.blockwise_q8_moment_kind().ok_or("q8 kind")?,
            current.blockwise_q8_codes().ok_or("q8 codes")?.to_vec(),
            current.blockwise_q8_scales().ok_or("q8 scales")?.to_vec(),
        )),
    }
}

fn encode_moment(
    kind: OptimizerMomentKind,
    logical: &[f32],
) -> Result<OptimizerMomentStorage, Box<dyn Error>> {
    let mut codes = vec![0_u8; logical.len()];
    let mut scales = Vec::new();
    for (logical_block, code_block) in logical
        .chunks(Q8_BLOCK_SIZE)
        .zip(codes.chunks_mut(Q8_BLOCK_SIZE))
    {
        scales.push(encode_q8_moment_block(kind, logical_block, code_block)?);
    }
    Ok(OptimizerMomentStorage::blockwise_q8(kind, codes, scales))
}

pub(super) fn parameter_values(
    source: &dyn OptimizerParameterSource,
    parameter_index: u64,
    count: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut values = vec![f32::NAN; count];
    source.copy_parameter_block(parameter_index, 0, &mut values)?;
    Ok(values)
}

pub(super) fn q8_block_bytes(
    moment: &OptimizerMomentStorage,
    block_number: usize,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let codes = moment.blockwise_q8_codes().ok_or("q8 codes")?;
    let scale = *moment
        .blockwise_q8_scales()
        .and_then(|scales| scales.get(block_number))
        .ok_or("q8 scale")?;
    let start = block_number * Q8_BLOCK_SIZE;
    let stop = (start + Q8_BLOCK_SIZE).min(codes.len());
    let mut bytes = codes[start..stop].to_vec();
    bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
    Ok(bytes)
}
