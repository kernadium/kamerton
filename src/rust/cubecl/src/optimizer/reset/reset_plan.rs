//! Authentication-first planning for one all-or-nothing optimizer reset.

use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant, ParameterShapePlan};
use kamerton_cryptography::sha256_hex_eq_constant_time;

use kamerton_host_optimizer::OptimizerResetMaterialRequest;
use kamerton_host_optimizer::reset::{
    AuthenticatedResetSlice, OptimizerResetMetadata, ResetEvidencePlan, advance_ledger_selections,
    authenticate_material, authenticate_reset_authorities, require_parameter_generation,
};

use super::load_artifact::PayloadIdentity;
use super::load_ledger::{decode_ledger, encode_ledger};
use super::step_validation::validate_state_layout;
use super::{
    CohortLayout, OptimizerNeuronResetGenerationEntry, OptimizerNeuronResetGenerationLedger,
    OptimizerParameterSource, OptimizerResetError, OptimizerResetMaterialProvider,
    OptimizerResetRequest, OptimizerResetSelection, OptimizerState, OptimizerStateLoadError,
};

/// Complete immutable authority and decoded material for one private resident transition.
pub(crate) struct OptimizerResetPlan {
    plan: ParameterShapePlan,
    layout: CohortLayout,
    evidence: ResetEvidencePlan<OptimizerNeuronResetGenerationLedger>,
}

impl OptimizerResetPlan {
    pub(crate) const fn parameter_plan(&self) -> &ParameterShapePlan {
        &self.plan
    }

    pub(crate) fn complete_evidence(
        self,
        optimizer_variant: OptimizerVariant,
        next_generation: &str,
    ) -> Result<super::OptimizerResetPublication, OptimizerResetError> {
        let ledger_payload = encode_ledger(&self.evidence.advanced_ledger)?;
        Ok(self
            .evidence
            .complete(ledger_payload, optimizer_variant, next_generation)?)
    }

    pub(crate) fn validate_candidate<Allocation>(
        &self,
        optimizer_variant: OptimizerVariant,
        state: &OptimizerState<Allocation>,
        generation: &str,
    ) -> Result<(), OptimizerResetError> {
        require_parameter_generation(
            state.parameter_generation_id(),
            generation,
            "candidate parameter generation",
        )?;
        validate_state_layout(&self.plan, self.layout, optimizer_variant, state)?;
        Ok(())
    }

    pub(crate) fn slices(&self) -> &[AuthenticatedResetSlice] {
        &self.evidence.slices
    }
}

/// Authenticates every host authority and material result before resident candidate allocation.
pub(crate) fn authenticate_reset<Source, Allocation, Provider>(
    configuration: &AdmittedConfiguration,
    parameter_source: &Source,
    current_state: &OptimizerState<Allocation>,
    current_ledger: &OptimizerNeuronResetGenerationLedger,
    request: OptimizerResetRequest<'_>,
    material_provider: &Provider,
) -> Result<OptimizerResetPlan, OptimizerResetError>
where
    Source: OptimizerParameterSource + ?Sized,
    Provider: OptimizerResetMaterialProvider + ?Sized,
{
    authenticate_reset_authorities(
        configuration,
        request.authorities,
        request.initialization_record,
        "identity",
        "seed or PRNG",
        false,
    )?;
    if let Some(field) = current_state.first_mutation_mismatch(
        configuration.model_configuration(),
        configuration
            .optimizer_configuration()
            .ok_or(OptimizerStateLoadError::MissingOptimizerConfiguration)?,
    )? {
        return Err(OptimizerStateLoadError::CompatibilityMismatch(field).into());
    }
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let layout = CohortLayout::derive_from_model(configuration.model_configuration())?;
    let generation = super::authentication::authenticate(&plan, parameter_source)?;
    require_current_state(configuration, layout, current_state, &generation, &request)?;
    let prior_ledger = authenticate_ledger(
        configuration,
        current_ledger,
        request.generation_ledger_payload,
        &request,
    )?;
    let (advanced_ledger, selections) = advance_ledger(
        configuration,
        layout,
        &prior_ledger,
        request.selected_coordinates,
    )?;
    let material_request = OptimizerResetMaterialRequest::new(request.authorities, selections);
    let material_result = material_provider.materialize(&material_request)?;
    let slices = authenticate_material(&plan, &material_request, material_result)?;
    if super::authentication::authenticate(&plan, parameter_source)? != generation {
        return Err(OptimizerResetError::InvalidAuthority(
            "parameter source changed during reset",
        ));
    }
    Ok(OptimizerResetPlan {
        plan,
        layout,
        evidence: ResetEvidencePlan {
            metadata: OptimizerResetMetadata::from_authorities(request.authorities, generation),
            advanced_ledger,
            slices,
        },
    })
}

fn require_current_state<Allocation>(
    configuration: &AdmittedConfiguration,
    layout: CohortLayout,
    state: &OptimizerState<Allocation>,
    generation: &str,
    request: &OptimizerResetRequest<'_>,
) -> Result<(), OptimizerResetError> {
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or(OptimizerStateLoadError::MissingOptimizerConfiguration)?;
    require_parameter_generation(
        request.authorities.current_parameter_generation_id,
        generation,
        "current parameter generation",
    )?;
    require_parameter_generation(
        state.parameter_generation_id(),
        generation,
        "current parameter generation",
    )?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    validate_state_layout(&plan, layout, optimizer.optimizer_variant(), state)?;
    Ok(())
}

fn authenticate_ledger(
    configuration: &AdmittedConfiguration,
    current: &OptimizerNeuronResetGenerationLedger,
    payload: &[u8],
    request: &OptimizerResetRequest<'_>,
) -> Result<OptimizerNeuronResetGenerationLedger, OptimizerResetError> {
    let identity = PayloadIdentity::from_bytes(payload)?;
    if !sha256_hex_eq_constant_time(
        identity.sha256(),
        request.authorities.generation_ledger_sha256,
    ) {
        return Err(OptimizerResetError::InvalidAuthority("neuron reset ledger"));
    }
    let decoded = decode_ledger(configuration.model_configuration(), payload, &identity)?;
    if &decoded != current
        || decoded.initialization_event_identity_sha256()
            != request.authorities.initialization_event_identity_sha256
    {
        return Err(OptimizerResetError::InvalidAuthority("neuron reset ledger"));
    }
    Ok(decoded)
}

fn advance_ledger(
    configuration: &AdmittedConfiguration,
    layout: CohortLayout,
    prior: &OptimizerNeuronResetGenerationLedger,
    coordinates: &[super::OptimizerResetCoordinate],
) -> Result<
    (
        OptimizerNeuronResetGenerationLedger,
        Vec<OptimizerResetSelection>,
    ),
    OptimizerResetError,
> {
    let (entries, selections) = advance_ledger_selections(
        configuration.model_configuration(),
        prior.entries(),
        coordinates,
        |entry| {
            (
                entry.block_number(),
                entry.intermediate_index(),
                entry.neuron_reset_generation(),
            )
        },
        |block, intermediate, generation| {
            OptimizerNeuronResetGenerationEntry::new(block, intermediate, generation)
                .map_err(|_| OptimizerResetError::InvalidAuthority("neuron reset ledger"))
        },
        |coordinate| {
            Ok(layout.intermediate_cohort_ordinal(
                coordinate.block_number(),
                coordinate.intermediate_index(),
            )?)
        },
        OptimizerResetError::from,
    )?;
    Ok((
        OptimizerNeuronResetGenerationLedger::from_entries(
            prior.initialization_event_identity_sha256(),
            entries,
        )?,
        selections,
    ))
}
