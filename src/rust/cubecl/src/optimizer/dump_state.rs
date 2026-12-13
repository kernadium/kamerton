//! Failure-atomic checkpoint projection of one complete resident optimizer state.

use kamerton_configuration::{
    AdmittedConfiguration, OptimizerStateCompatibility, OptimizerVariant, ParameterShapePlan,
};
use kamerton_cryptography::sha256_hex_eq_constant_time;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};

use super::authentication::authenticate;
use super::load_artifact::{
    OptimizerStateArtifact, PayloadIdentity, authenticate_artifact, encode_artifact,
    require_member_extents,
};
use super::load_layout::{StateRecordLayout, StateRecordRole, entry_for_role, physical_layout};
use super::load_ledger::{OptimizerNeuronResetGenerationLedger, decode_ledger, encode_ledger};
use super::load_validation::decode_state_records;
use super::{
    OptimizerMomentKind, OptimizerMomentState, OptimizerParameterSource, OptimizerState,
    OptimizerStateDump, OptimizerStateDumpError, OptimizerStateDumpPort, OptimizerStateLoadError,
    OptimizerStateTensor,
};

/// Materializes one complete resident optimizer state at an explicit checkpoint boundary.
///
/// The operation performs no training-time host shuttle. State, ledger, TensorPack, descriptor,
/// configuration, and parameter-generation bindings are staged and reread privately. Nothing is
/// returned unless the final live parameter generation still matches the initial authority.
///
/// # Errors
///
/// Returns the first typed authority, inventory, checkpoint-readback, numeric-domain, canonical
/// encoding, complete-reread, or final-generation refusal without exposing a partial member.
pub fn dump_state<Source, Port>(
    configuration: &AdmittedConfiguration,
    parameter_source: &Source,
    state: &OptimizerState<Port::Allocation>,
    ledger: &OptimizerNeuronResetGenerationLedger,
    checkpoint_port: &Port,
) -> Result<OptimizerStateDump, OptimizerStateDumpError>
where
    Source: OptimizerParameterSource + ?Sized,
    Port: OptimizerStateDumpPort,
{
    dump_state_with_update_count(
        configuration,
        parameter_source,
        state,
        ledger,
        checkpoint_port,
    )
    .map(|(dump, _)| dump)
}

pub(crate) fn dump_state_with_update_count<Source, Port>(
    configuration: &AdmittedConfiguration,
    parameter_source: &Source,
    state: &OptimizerState<Port::Allocation>,
    ledger: &OptimizerNeuronResetGenerationLedger,
    checkpoint_port: &Port,
) -> Result<(OptimizerStateDump, u64), OptimizerStateDumpError>
where
    Source: OptimizerParameterSource + ?Sized,
    Port: OptimizerStateDumpPort,
{
    let checkpoint = authenticate_checkpoint(configuration, parameter_source, state)?;
    let (ledger_bytes, ledger_identity) = encode_and_reread_ledger(configuration, ledger)?;
    let (state_bytes, state_identity, update_count) =
        readback_state(state, &checkpoint.layout, checkpoint_port)?;
    let ledger_sha256 = ledger_identity.sha256().to_owned();
    let state_sha256 = state_identity.sha256().to_owned();
    let artifact = OptimizerStateArtifact::new(
        state
            .persisted_artifact()
            .map_or(configuration.configuration_sha256(), |value| {
                value.configuration_sha256()
            }),
        checkpoint.compatibility,
        checkpoint.variant,
        &checkpoint.generation,
        ledger_identity,
        state_identity,
    )?;
    if state
        .persisted_artifact()
        .is_some_and(|original| original != &artifact)
    {
        return Err(OptimizerStateLoadError::InvalidDescriptor.into());
    }
    let dump = OptimizerStateDump::from_owned_with_member_sha256s(
        encode_artifact(&artifact)?,
        state_bytes,
        ledger_bytes,
        state_sha256,
        ledger_sha256,
    )
    .map_err(|_error| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    let authenticated = authenticate_artifact(configuration, dump.as_load_artifacts())?;
    authenticated.require_generation(&checkpoint.generation)?;
    require_member_extents(&authenticated, dump.as_load_artifacts())?;
    require_final_generation(&checkpoint.plan, parameter_source, &checkpoint.generation)?;
    Ok((dump, update_count))
}

/// Materializes only the canonical optimizer-state TensorPack at an explicit checkpoint boundary.
///
/// Fresh initialization needs these exact bytes before its ordinary lineage record, and
/// therefore the reset-ledger root, exists. It applies the same authority, inventory, readback,
/// reread, and final-generation checks as [`dump_state`], whose later complete dump must
/// reproduce these bytes exactly.
///
/// # Errors
///
/// Returns the first typed authority, inventory, checkpoint-readback, canonical encoding,
/// complete-reread, or final-generation refusal without exposing partial bytes.
pub fn dump_state_tensorpack<Source, Port>(
    configuration: &AdmittedConfiguration,
    parameter_source: &Source,
    state: &OptimizerState<Port::Allocation>,
    checkpoint_port: &Port,
) -> Result<Vec<u8>, OptimizerStateDumpError>
where
    Source: OptimizerParameterSource + ?Sized,
    Port: OptimizerStateDumpPort,
{
    let checkpoint = authenticate_checkpoint(configuration, parameter_source, state)?;
    let (state_bytes, _identity, _update_count) =
        readback_state(state, &checkpoint.layout, checkpoint_port)?;
    require_final_generation(&checkpoint.plan, parameter_source, &checkpoint.generation)?;
    Ok(state_bytes)
}

/// Complete pre-readback authority shared by both checkpoint projections.
struct AuthenticatedCheckpoint {
    compatibility: OptimizerStateCompatibility,
    plan: ParameterShapePlan,
    generation: String,
    variant: OptimizerVariant,
    layout: Vec<StateRecordLayout>,
}

fn authenticate_checkpoint<Allocation>(
    configuration: &AdmittedConfiguration,
    parameter_source: &(impl OptimizerParameterSource + ?Sized),
    state: &OptimizerState<Allocation>,
) -> Result<AuthenticatedCheckpoint, OptimizerStateDumpError> {
    let compatibility = OptimizerStateCompatibility::derive(configuration)
        .map_err(OptimizerStateLoadError::from)?;
    if let Some(field) = state
        .first_mutation_mismatch(
            configuration.model_configuration(),
            configuration
                .optimizer_configuration()
                .ok_or(OptimizerStateLoadError::MissingOptimizerConfiguration)?,
        )
        .map_err(OptimizerStateLoadError::from)?
    {
        return Err(OptimizerStateLoadError::CompatibilityMismatch(field).into());
    }
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let generation = authenticate(&plan, parameter_source)?;
    let variant = authenticate_state(configuration, &plan, &generation, state)?;
    let layout = physical_layout(configuration.model_configuration(), variant)?;
    authenticate_resident_inventory(&plan, state, &layout)?;
    Ok(AuthenticatedCheckpoint {
        compatibility,
        plan,
        generation,
        variant,
        layout,
    })
}

fn readback_state<Port: OptimizerStateDumpPort>(
    state: &OptimizerState<Port::Allocation>,
    layout: &[StateRecordLayout],
    checkpoint_port: &Port,
) -> Result<(Vec<u8>, PayloadIdentity, u64), OptimizerStateDumpError> {
    checkpoint_port.synchronize_checkpoint()?;
    let records = checkpoint_records(state, layout, checkpoint_port)?;
    let state_bytes = encode_tensorpack(records)?;
    let state_identity = PayloadIdentity::from_bytes(&state_bytes)?;
    let reread = decode_state_records(&state_bytes, &state_identity, layout)?;
    let update_count = reread_update_count(layout, &reread)?;
    Ok((state_bytes, state_identity, update_count))
}

fn reread_update_count(
    layout: &[StateRecordLayout],
    records: &[TensorRecord],
) -> Result<u64, OptimizerStateLoadError> {
    let (_, record) = layout
        .iter()
        .zip(records)
        .find(|(entry, _)| entry.role() == StateRecordRole::UpdateCount)
        .ok_or(OptimizerStateLoadError::StateInventoryMismatch)?;
    let bytes: [u8; 8] = record
        .payload()
        .try_into()
        .map_err(|_| OptimizerStateLoadError::StateInventoryMismatch)?;
    Ok(u64::from_le_bytes(bytes))
}

fn authenticate_state<Allocation>(
    configuration: &AdmittedConfiguration,
    plan: &ParameterShapePlan,
    generation: &str,
    state: &OptimizerState<Allocation>,
) -> Result<OptimizerVariant, OptimizerStateDumpError> {
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or(OptimizerStateLoadError::MissingOptimizerConfiguration)?;
    let variant = optimizer.optimizer_variant();
    if state.optimizer_variant() != variant {
        return Err(OptimizerStateLoadError::OptimizerVariantMismatch.into());
    }
    if !sha256_hex_eq_constant_time(state.parameter_generation_id(), generation) {
        return Err(OptimizerStateLoadError::ParameterGenerationMismatch.into());
    }
    let expected = usize::try_from(plan.parameter_count())
        .map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)?;
    if state.parameter_states().len() != expected {
        return Err(OptimizerStateLoadError::StateInventoryMismatch.into());
    }
    Ok(variant)
}

fn authenticate_resident_inventory<Allocation>(
    plan: &ParameterShapePlan,
    state: &OptimizerState<Allocation>,
    layout: &[StateRecordLayout],
) -> Result<(), OptimizerStateDumpError> {
    for index in 0..plan.parameter_count() {
        let expected = plan
            .descriptor(index)
            .map_err(OptimizerStateLoadError::from)?;
        let observed = state
            .parameter_states()
            .get(as_index(index)?)
            .ok_or(OptimizerStateLoadError::StateInventoryMismatch)?
            .parameter_descriptor();
        if observed.canonical_name() != expected.canonical_name()
            || observed.shape() != expected.shape()
        {
            return Err(OptimizerStateLoadError::StateInventoryMismatch.into());
        }
    }
    for entry in layout {
        let tensor = tensor_for_role(state, entry.role())?;
        if tensor.descriptor() != entry.descriptor() {
            return Err(OptimizerStateLoadError::StateInventoryMismatch.into());
        }
    }
    let expected_cohorts = entry_for_role(layout, StateRecordRole::FirstBetaProduct)?
        .descriptor()
        .shape()
        .element_count();
    if state.cohort_ages().cohort_count() != expected_cohorts {
        return Err(OptimizerStateLoadError::StateInventoryMismatch.into());
    }
    Ok(())
}

fn encode_and_reread_ledger(
    configuration: &AdmittedConfiguration,
    ledger: &OptimizerNeuronResetGenerationLedger,
) -> Result<(Vec<u8>, PayloadIdentity), OptimizerStateDumpError> {
    let bytes = encode_ledger(ledger)?;
    let identity = PayloadIdentity::from_bytes(&bytes)?;
    let reread = decode_ledger(configuration.model_configuration(), &bytes, &identity)?;
    if &reread != ledger {
        return Err(OptimizerStateLoadError::InvalidLedger.into());
    }
    Ok((bytes, identity))
}

fn checkpoint_records<Port: OptimizerStateDumpPort>(
    state: &OptimizerState<Port::Allocation>,
    layout: &[StateRecordLayout],
    port: &Port,
) -> Result<Vec<TensorRecord>, OptimizerStateDumpError> {
    let mut records = Vec::new();
    records
        .try_reserve_exact(layout.len())
        .map_err(|_| OptimizerStateLoadError::AllocationFailed)?;
    for entry in layout {
        let descriptor = entry.descriptor();
        let tensor = tensor_for_role(state, entry.role())?;
        let payload = port.readback(descriptor, tensor.allocation())?;
        records.push(TensorRecord::new(
            TensorName::parse(descriptor.canonical_name())?,
            descriptor.data_type(),
            descriptor.shape().dimensions().to_vec(),
            payload,
        )?);
    }
    Ok(records)
}

fn tensor_for_role<Allocation>(
    state: &OptimizerState<Allocation>,
    role: StateRecordRole,
) -> Result<&OptimizerStateTensor<Allocation>, OptimizerStateLoadError> {
    match role {
        StateRecordRole::Binary32First(index) => binary_moment(state, index, true),
        StateRecordRole::Binary32Second(index) => binary_moment(state, index, false),
        StateRecordRole::Q8FirstCode(index) => q8_moment(state, index, true, true),
        StateRecordRole::Q8FirstScale(index) => q8_moment(state, index, true, false),
        StateRecordRole::Q8SecondCode(index) => q8_moment(state, index, false, true),
        StateRecordRole::Q8SecondScale(index) => q8_moment(state, index, false, false),
        StateRecordRole::FirstBetaProduct => Ok(state.cohort_ages().first_beta_product()),
        StateRecordRole::SecondBetaProduct => Ok(state.cohort_ages().second_beta_product()),
        StateRecordRole::UpdateCount => Ok(state.cohort_ages().update_count()),
    }
}

fn binary_moment<Allocation>(
    state: &OptimizerState<Allocation>,
    index: u64,
    first: bool,
) -> Result<&OptimizerStateTensor<Allocation>, OptimizerStateLoadError> {
    let moment = moment(state, index, first)?;
    match moment {
        OptimizerMomentState::Binary32(tensor) => Ok(tensor),
        OptimizerMomentState::BlockwiseQ8(_) => {
            Err(OptimizerStateLoadError::StateInventoryMismatch)
        }
    }
}

fn q8_moment<Allocation>(
    state: &OptimizerState<Allocation>,
    index: u64,
    first: bool,
    code: bool,
) -> Result<&OptimizerStateTensor<Allocation>, OptimizerStateLoadError> {
    let expected_kind = if first {
        OptimizerMomentKind::First
    } else {
        OptimizerMomentKind::Second
    };
    let OptimizerMomentState::BlockwiseQ8(q8) = moment(state, index, first)? else {
        return Err(OptimizerStateLoadError::StateInventoryMismatch);
    };
    if q8.moment_kind() != expected_kind {
        return Err(OptimizerStateLoadError::StateInventoryMismatch);
    }
    Ok(if code {
        q8.moment_code()
    } else {
        q8.moment_scale()
    })
}

fn moment<Allocation>(
    state: &OptimizerState<Allocation>,
    index: u64,
    first: bool,
) -> Result<&OptimizerMomentState<Allocation>, OptimizerStateLoadError> {
    let parameter = state
        .parameter_states()
        .get(as_index(index)?)
        .ok_or(OptimizerStateLoadError::StateInventoryMismatch)?;
    Ok(if first {
        parameter.first_moment()
    } else {
        parameter.second_moment()
    })
}

fn as_index(index: u64) -> Result<usize, OptimizerStateLoadError> {
    usize::try_from(index).map_err(|_| OptimizerStateLoadError::ResourceBudgetOverflow)
}

fn require_final_generation(
    plan: &ParameterShapePlan,
    source: &(impl OptimizerParameterSource + ?Sized),
    expected: &str,
) -> Result<(), OptimizerStateDumpError> {
    let observed = authenticate(plan, source)?;
    if sha256_hex_eq_constant_time(&observed, expected) {
        Ok(())
    } else {
        Err(OptimizerStateLoadError::ParameterGenerationMismatch.into())
    }
}
