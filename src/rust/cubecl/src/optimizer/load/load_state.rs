//! Authenticated optimizer-state load followed by private consumer-owned upload.

use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant, ParameterShapePlan};
use kamerton_tensorpack::TensorRecord;

use super::load_artifact::{
    OptimizerStateLoadArtifacts, authenticate_artifact, require_member_extents,
};
use super::load_layout::{StateRecordLayout, StateRecordRole, entry_for_role, physical_layout};
use super::load_ledger::{OptimizerNeuronResetGenerationLedger, decode_ledger};
use super::load_validation::decode_state_records;
use super::{
    OptimizerBlockwiseQ8MomentState, OptimizerCohortAgeState, OptimizerMomentKind,
    OptimizerMomentState, OptimizerParameterMomentState, OptimizerParameterSource, OptimizerState,
    OptimizerStateAllocationPort, OptimizerStateLoadError, OptimizerStateLoadPort,
    OptimizerStateTensor,
};
use kamerton_host_optimizer::resident::{BlockwiseQ8MomentLayout, uses_blockwise_q8};

type OptimizerMomentPair<Allocation> = (
    OptimizerMomentState<Allocation>,
    OptimizerMomentState<Allocation>,
);

/// One complete fresh resident optimizer state and its authenticated reset-continuity ledger.
pub struct OptimizerStateLoadCandidate<Allocation> {
    optimizer_state: OptimizerState<Allocation>,
    neuron_reset_ledger: OptimizerNeuronResetGenerationLedger,
}

impl<Allocation> OptimizerStateLoadCandidate<Allocation> {
    /// Returns the fresh complete resident state without transferring ownership.
    #[must_use]
    pub const fn optimizer_state(&self) -> &OptimizerState<Allocation> {
        &self.optimizer_state
    }

    /// Returns the authenticated reset-continuity ledger.
    #[must_use]
    pub const fn neuron_reset_ledger(&self) -> &OptimizerNeuronResetGenerationLedger {
        &self.neuron_reset_ledger
    }

    /// Transfers both mutually authenticated candidate values.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        OptimizerState<Allocation>,
        OptimizerNeuronResetGenerationLedger,
    ) {
        (self.optimizer_state, self.neuron_reset_ledger)
    }
}

/// Authenticates and uploads one complete optimizer-state snapshot into fresh private storage.
///
/// Descriptor, configuration, parameter generation, member identities, ledger grammar, TensorPack
/// inventory, numeric domains, and q8 canonical blocks are validated before the first provider
/// allocation. A final parameter-source authentication and provider synchronization must succeed
/// before the candidate becomes observable. Callers retain and replace any prior state only after
/// this function returns success.
///
/// # Errors
///
/// Returns the first typed authority, descriptor, member, ledger, TensorPack, state-domain,
/// allocation, synchronization, or final-generation refusal without returning a partial state.
pub fn load_state<Source, Port>(
    configuration: &AdmittedConfiguration,
    parameter_source: &Source,
    artifacts: OptimizerStateLoadArtifacts<'_>,
    allocation_port: &Port,
) -> Result<OptimizerStateLoadCandidate<Port::Allocation>, OptimizerStateLoadError>
where
    Source: OptimizerParameterSource + ?Sized,
    Port: OptimizerStateLoadPort,
{
    let artifact = authenticate_artifact(configuration, artifacts)?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let generation = super::authentication::authenticate(&plan, parameter_source)?;
    artifact.require_generation(&generation)?;
    require_member_extents(&artifact, artifacts)?;
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or(OptimizerStateLoadError::MissingOptimizerConfiguration)?;
    let ledger = decode_ledger(
        configuration.model_configuration(),
        artifacts.neuron_reset_ledger_bytes(),
        &artifact.ledger(),
    )?;
    let layout = physical_layout(
        configuration.model_configuration(),
        artifact.optimizer_variant(),
    )?;
    let records = decode_state_records(
        artifacts.state_tensorpack_bytes(),
        &artifact.state(),
        &layout,
    )?;
    let cohort_mappings = super::device_bindings::ParameterCohortMapping::for_model(
        &plan,
        configuration.model_configuration(),
    )?;
    let state = upload_state(
        &plan,
        optimizer.optimizer_variant(),
        &generation,
        &layout,
        &records,
        cohort_mappings,
        allocation_port,
    )?;
    OptimizerStateAllocationPort::synchronize(allocation_port)?;
    if super::authentication::authenticate(&plan, parameter_source)? != generation {
        return Err(OptimizerStateLoadError::ParameterGenerationMismatch);
    }
    Ok(OptimizerStateLoadCandidate {
        optimizer_state: state.with_persisted_artifact(artifact),
        neuron_reset_ledger: ledger,
    })
}

fn upload_state<Port: OptimizerStateLoadPort>(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
    generation: &str,
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
    cohort_mappings: Box<[super::device_bindings::ParameterCohortMapping]>,
    port: &Port,
) -> Result<OptimizerState<Port::Allocation>, OptimizerStateLoadError> {
    let mut parameter_states = Vec::new();
    parameter_states
        .try_reserve_exact(
            usize::try_from(plan.parameter_count())
                .map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?,
        )
        .map_err(|_| OptimizerStateLoadError::AllocationFailed)?;
    for index in 0..plan.parameter_count() {
        let parameter = plan.descriptor(index)?;
        let (first, second) = upload_moments(variant, index, &parameter, layout, records, port)?;
        parameter_states.push(OptimizerParameterMomentState::new(parameter, first, second));
    }
    let (ages, update_count) = upload_ages(layout, records, port)?;
    Ok(OptimizerState::new(
        variant,
        parameter_states.into_boxed_slice(),
        ages,
        cohort_mappings,
        copy_string(generation)?,
    )
    .with_update_count(update_count))
}

fn upload_moments<Port: OptimizerStateLoadPort>(
    variant: OptimizerVariant,
    index: u64,
    parameter: &kamerton_configuration::ParameterShapeDescriptor,
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
    port: &Port,
) -> Result<OptimizerMomentPair<Port::Allocation>, OptimizerStateLoadError> {
    if uses_blockwise_q8(variant, parameter) {
        return Ok((
            upload_q8_moment(
                index,
                parameter,
                OptimizerMomentKind::First,
                layout,
                records,
                port,
            )?,
            upload_q8_moment(
                index,
                parameter,
                OptimizerMomentKind::Second,
                layout,
                records,
                port,
            )?,
        ));
    }
    Ok((
        OptimizerMomentState::Binary32(upload_tensor(
            StateRecordRole::Binary32First(index),
            layout,
            records,
            port,
        )?),
        OptimizerMomentState::Binary32(upload_tensor(
            StateRecordRole::Binary32Second(index),
            layout,
            records,
            port,
        )?),
    ))
}

fn upload_q8_moment<Port: OptimizerStateLoadPort>(
    index: u64,
    parameter: &kamerton_configuration::ParameterShapeDescriptor,
    kind: OptimizerMomentKind,
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
    port: &Port,
) -> Result<OptimizerMomentState<Port::Allocation>, OptimizerStateLoadError> {
    let moment_layout = BlockwiseQ8MomentLayout::new(parameter, kind)?;
    let (code_role, scale_role) = match kind {
        OptimizerMomentKind::First => (
            StateRecordRole::Q8FirstCode(index),
            StateRecordRole::Q8FirstScale(index),
        ),
        OptimizerMomentKind::Second => (
            StateRecordRole::Q8SecondCode(index),
            StateRecordRole::Q8SecondScale(index),
        ),
    };
    let code = upload_tensor(code_role, layout, records, port)?;
    let scale = upload_tensor(scale_role, layout, records, port)?;
    Ok(OptimizerMomentState::BlockwiseQ8(
        OptimizerBlockwiseQ8MomentState::new(moment_layout.moment_kind(), code, scale),
    ))
}

fn upload_ages<Port: OptimizerStateLoadPort>(
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
    port: &Port,
) -> Result<(OptimizerCohortAgeState<Port::Allocation>, u64), OptimizerStateLoadError> {
    let first = upload_tensor(StateRecordRole::FirstBetaProduct, layout, records, port)?;
    let second = upload_tensor(StateRecordRole::SecondBetaProduct, layout, records, port)?;
    let count_index = layout
        .iter()
        .position(|entry| entry.role() == StateRecordRole::UpdateCount)
        .ok_or(OptimizerStateLoadError::StateInventoryMismatch)?;
    let count_bytes: [u8; 8] = records
        .get(count_index)
        .ok_or(OptimizerStateLoadError::StateInventoryMismatch)?
        .payload()
        .try_into()
        .map_err(|_| OptimizerStateLoadError::StateInventoryMismatch)?;
    let update_count = upload_tensor(StateRecordRole::UpdateCount, layout, records, port)?;
    Ok((
        OptimizerCohortAgeState::new(
            first.descriptor().shape().element_count(),
            first,
            second,
            update_count,
        ),
        u64::from_le_bytes(count_bytes),
    ))
}

fn upload_tensor<Port: OptimizerStateLoadPort>(
    role: StateRecordRole,
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
    port: &Port,
) -> Result<OptimizerStateTensor<Port::Allocation>, OptimizerStateLoadError> {
    let index = layout
        .iter()
        .position(|entry| entry.role() == role)
        .ok_or(OptimizerStateLoadError::StateInventoryMismatch)?;
    let entry = entry_for_role(layout, role)?;
    let record = records
        .get(index)
        .ok_or(OptimizerStateLoadError::StateInventoryMismatch)?;
    let descriptor = entry.descriptor().clone();
    let allocation = port.upload(&descriptor, record.payload())?;
    Ok(OptimizerStateTensor::new(descriptor, allocation))
}

fn copy_string(value: &str) -> Result<String, OptimizerStateLoadError> {
    let mut copied = String::new();
    copied
        .try_reserve_exact(value.len())
        .map_err(|_| OptimizerStateLoadError::AllocationFailed)?;
    copied.push_str(value);
    Ok(copied)
}
