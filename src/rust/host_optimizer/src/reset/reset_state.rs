//! Atomic optimizer reset orchestration over parameters, state, ledger, and event.

use kamerton_cryptography::{
    Sha256, is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time,
};

use crate::configuration::{OptimizerConfiguration, ParameterShapePlan};

use kamerton_contracts::v1::OptimizerResetMaterialRequest;

use super::authentication::authenticate;
use super::cohort_layout::CohortLayout;
use super::neuron_reset_ledger_codec::{decode_ledger, encode_ledger};
use super::reset::{
    AuthenticatedResetSlice, OptimizerResetMetadata, OptimizerResetPublication, ResetFailureKind,
    authenticate_material, build_reset_slices, check_ascending_coordinates, publish_reset_event,
    require_parameter_generation, upsert_ledger_coordinate,
};
use super::reset_contract::{RESET_CONFIGURATION_IDENTITY, neuron_reset_prng_identity};
use super::reset_transition::apply_reset_transition;
use super::state_validation::validate_state;
use super::{
    NeuronResetGenerationEntry, NeuronResetGenerationLedger, OptimizerParameterUpdateTransaction,
    OptimizerResetCandidate, OptimizerResetCoordinate, OptimizerResetError,
    OptimizerResetMaterialProvider, OptimizerResetRequest, OptimizerResetSelection, OptimizerState,
    OptimizerStateAndLedger, OptimizerStateError, PayloadIdentity,
};

/// Builds one complete reset candidate without adopting any mutable engine state.
///
/// The staging constructor receives only the already-derived fresh event generation after all
/// authorities and material authenticate. Its completed source must retain that exact generation.
/// No imported event or checkpoint generation is recomputed by this fresh-execution operation.
///
/// # Errors
///
/// Returns the first typed authority, selection, material, transaction, numeric, or state refusal.
pub fn reset_state(
    plan: &ParameterShapePlan,
    configuration: &OptimizerConfiguration,
    configuration_sha256: &str,
    request: OptimizerResetRequest<'_>,
    material_provider: &dyn OptimizerResetMaterialProvider,
    transaction: impl FnOnce(
        &str,
    ) -> Result<
        Box<dyn OptimizerParameterUpdateTransaction>,
        OptimizerResetError,
    >,
) -> Result<OptimizerResetCandidate, OptimizerResetError> {
    authenticate_authorities(configuration_sha256, &request)?;
    request
        .current
        .optimizer_state()
        .require_mutation_compatibility(plan, configuration)?;
    let current_generation = authenticate(plan, request.parameter_source)?;
    require_parameter_generation(
        &current_generation,
        request.current_parameter_generation_id,
        "current parameter generation",
    )?;
    let current_state = request.current.optimizer_state();
    validate_state(
        plan,
        configuration.optimizer_variant(),
        &current_generation,
        current_state,
    )?;
    let prior_ledger = authenticate_ledger(plan, &request)?;
    let (advanced_ledger, selections) =
        advance_ledger(plan, &prior_ledger, request.selected_coordinates)?;
    let material_request = material_request(&request, selections);
    let provider_result = material_provider.materialize(&material_request)?;
    let slices = authenticate_material(plan, &material_request, provider_result)?;
    let event = prepare_event(
        plan,
        configuration.optimizer_variant(),
        &request,
        &slices,
        advanced_ledger,
    )?;
    let mut parameter_transaction = transaction(event.event.post_parameter_generation_id())?;
    if current_generation != parameter_transaction.source_parameter_generation_id() {
        return Err(OptimizerResetError::InvalidAuthority(
            "transaction source generation",
        ));
    }
    let transition = apply_reset_transition(
        plan,
        request.parameter_source,
        current_state,
        &slices,
        parameter_transaction.as_mut(),
    )?;
    complete_candidate(
        plan,
        configuration,
        &request,
        transition,
        event,
        parameter_transaction,
    )
}

fn complete_candidate(
    plan: &ParameterShapePlan,
    configuration: &OptimizerConfiguration,
    request: &OptimizerResetRequest<'_>,
    transition: super::reset_transition::ResetTransition,
    event: OptimizerResetPublication<NeuronResetGenerationLedger>,
    parameter_transaction: Box<dyn OptimizerParameterUpdateTransaction>,
) -> Result<OptimizerResetCandidate, OptimizerResetError> {
    if authenticate(plan, request.parameter_source)? != request.current_parameter_generation_id {
        return Err(OptimizerResetError::InvalidAuthority(
            "parameter source changed during reset",
        ));
    }
    let next_parameter_source = parameter_transaction.complete()?;
    let next_generation = authenticate(plan, next_parameter_source.as_ref())?;
    if next_generation == request.current_parameter_generation_id {
        return Err(OptimizerResetError::ParameterGenerationUnchanged);
    }
    if next_generation != event.event.post_parameter_generation_id() {
        return Err(OptimizerResetError::InvalidAuthority(
            "derived reset generation",
        ));
    }
    let next_state = OptimizerState::fresh(
        configuration.optimizer_variant(),
        transition.entries,
        transition.cohort_ages,
        next_generation.clone(),
    )
    .after_mutation(request.current.optimizer_state());
    validate_state(
        plan,
        configuration.optimizer_variant(),
        &next_generation,
        &next_state,
    )?;
    Ok(OptimizerResetCandidate {
        parameter_source: next_parameter_source,
        state_and_ledger: OptimizerStateAndLedger::new(next_state, event.ledger),
        generation_ledger_payload: event.ledger_payload,
        generation_ledger_sha256: event.ledger_sha256,
        event: event.event,
        event_payload: event.event_payload,
        event_sha256: event.event_sha256,
    })
}

fn authenticate_authorities(
    expected_configuration_sha256: &str,
    request: &OptimizerResetRequest<'_>,
) -> Result<(), OptimizerResetError> {
    if request.configuration_identity != RESET_CONFIGURATION_IDENTITY {
        return Err(OptimizerResetError::InvalidAuthority(
            "configuration identity",
        ));
    }
    if !is_lowercase_sha256_hex(expected_configuration_sha256)
        || !is_lowercase_sha256_hex(request.configuration_sha256)
        || !sha256_hex_eq_constant_time(expected_configuration_sha256, request.configuration_sha256)
    {
        return Err(OptimizerResetError::InvalidAuthority(
            "configuration SHA-256",
        ));
    }
    let required = [
        request.current_parameter_generation_id,
        request.action_identity_sha256,
        request.generation_ledger_sha256,
    ];
    if required.iter().any(|value| !is_lowercase_sha256_hex(value))
        || request
            .policy_identity_sha256
            .is_some_and(|value| !is_lowercase_sha256_hex(value))
        || request.neuron_reset_prng_id
            != neuron_reset_prng_identity().map_err(OptimizerResetError::InvalidAuthority)?
    {
        return Err(OptimizerResetError::InvalidAuthority("reset request"));
    }
    Ok(())
}

fn authenticate_ledger(
    plan: &ParameterShapePlan,
    request: &OptimizerResetRequest<'_>,
) -> Result<NeuronResetGenerationLedger, OptimizerResetError> {
    let identity = PayloadIdentity::new(
        u64::try_from(request.generation_ledger_payload.len())
            .map_err(|_| OptimizerResetError::ExtentUnrepresentable)?,
        request.generation_ledger_sha256,
    )?;
    let decoded = decode_ledger(plan, request.generation_ledger_payload, &identity)?;
    if &decoded != request.current.neuron_reset_generation_ledger() {
        return Err(OptimizerResetError::InvalidAuthority("neuron reset ledger"));
    }
    request
        .initialization_record
        .require_training_lineage(
            plan.model_configuration(),
            decoded.initialization_event_identity_sha256(),
        )
        .map_err(|_| OptimizerResetError::InvalidAuthority("ordinary initialization lineage"))?;
    Ok(decoded)
}

fn advance_ledger(
    plan: &ParameterShapePlan,
    prior: &NeuronResetGenerationLedger,
    coordinates: &[OptimizerResetCoordinate],
) -> Result<(NeuronResetGenerationLedger, Vec<OptimizerResetSelection>), OptimizerResetError> {
    check_ascending_coordinates(coordinates)?;
    let layout = CohortLayout::derive(plan)?;
    let mut entries = prior.entries().to_vec();
    let mut selections = Vec::new();
    selections
        .try_reserve_exact(coordinates.len())
        .map_err(|_| OptimizerResetError::AllocationFailed)?;
    for coordinate in coordinates {
        let ordinal = layout
            .intermediate_cohort_ordinal(coordinate.block_number(), coordinate.intermediate_index())
            .map_err(OptimizerStateError::from)?;
        let generation = upsert_ledger_coordinate(
            &mut entries,
            *coordinate,
            |entry| {
                (
                    entry.block_number(),
                    entry.intermediate_index(),
                    entry.neuron_reset_generation(),
                )
            },
            |block, intermediate, generation| {
                Ok(NeuronResetGenerationEntry::new(
                    block,
                    intermediate,
                    generation,
                )?)
            },
            OptimizerResetError::from,
        )?;
        selections.push(OptimizerResetSelection::new(
            *coordinate,
            ordinal,
            generation,
        ));
    }
    Ok((
        NeuronResetGenerationLedger::new(prior.initialization_event_identity_sha256(), entries)?,
        selections,
    ))
}

fn material_request(
    request: &OptimizerResetRequest<'_>,
    selections: Vec<OptimizerResetSelection>,
) -> OptimizerResetMaterialRequest {
    let seed = format!("0x{:016x}", request.initialization_record.parameter_seed());
    OptimizerResetMaterialRequest::new(
        kamerton_contracts::v1::OptimizerResetAuthorityValues {
            configuration_identity: request.configuration_identity,
            configuration_sha256: request.configuration_sha256,
            current_parameter_generation_id: request.current_parameter_generation_id,
            parameter_seed_identity: &seed,
            initialization_event_identity_sha256: request
                .current
                .neuron_reset_generation_ledger()
                .initialization_event_identity_sha256(),
            generation_ledger_sha256: request.generation_ledger_sha256,
            action_identity_sha256: request.action_identity_sha256,
            policy_identity_sha256: request.policy_identity_sha256,
            neuron_reset_prng_id: request.neuron_reset_prng_id,
        },
        selections,
    )
}

fn prepare_event(
    plan: &ParameterShapePlan,
    optimizer_variant: crate::configuration::OptimizerVariant,
    request: &OptimizerResetRequest<'_>,
    slices: &[AuthenticatedResetSlice],
    advanced_ledger: NeuronResetGenerationLedger,
) -> Result<OptimizerResetPublication<NeuronResetGenerationLedger>, OptimizerResetError> {
    let ledger_payload = encode_ledger(plan, &advanced_ledger)?;
    let ledger_sha256 = sha256_hex(&ledger_payload);
    let metadata = OptimizerResetMetadata {
        current_generation: request.current_parameter_generation_id.to_owned(),
        prior_ledger_sha256: request.generation_ledger_sha256.to_owned(),
        action_identity_sha256: request.action_identity_sha256.to_owned(),
        initialization_event_identity_sha256: request
            .current
            .neuron_reset_generation_ledger()
            .initialization_event_identity_sha256()
            .to_owned(),
        policy_identity_sha256: request.policy_identity_sha256.map(str::to_owned),
        parameter_seed_identity: format!(
            "0x{:016x}",
            request.initialization_record.parameter_seed()
        ),
    };
    let selected_slices = build_reset_slices(slices)?;
    let mut generation = Sha256::new();
    generation.update(format!("kamerton:{}:reset-transaction:1\0", request.engine_id).as_bytes());
    generation.update(
        &kamerton_contracts::v1::encode_optimizer_reset_event_values(
            &metadata.event_values(optimizer_variant, "", &ledger_sha256),
            &selected_slices,
            false,
        )
        .map_err(ResetFailureKind::from)?,
    );
    let next_generation = generation.finalize_hex();
    Ok(publish_reset_event(
        advanced_ledger,
        ledger_payload,
        ledger_sha256,
        &metadata,
        selected_slices,
        optimizer_variant,
        &next_generation,
    )?)
}
