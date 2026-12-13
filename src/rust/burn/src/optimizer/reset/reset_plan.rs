//! Authentication-first planning for one all-or-nothing rust_burn optimizer reset.

use kamerton_configuration::{
    AdmittedConfiguration, ModelConfiguration, OptimizerVariant, ParameterShapePlan,
};
use kamerton_contracts::v1::{
    NeuronResetGenerationEntry, NeuronResetGenerationLedger, decode_neuron_reset_generation_ledger,
};
use kamerton_cryptography::{is_lowercase_sha256_hex, sha256_hex, sha256_hex_eq_constant_time};

use kamerton_host_optimizer::OptimizerResetMaterialRequest;
use kamerton_host_optimizer::reset::{
    AuthenticatedResetSlice, OptimizerResetMetadata, ResetEvidencePlan, advance_ledger_selections,
    authenticate_material, authenticate_reset_authorities, require_parameter_generation,
};

use super::{
    OptimizerCohortBroadcast, OptimizerParameterSource, OptimizerResetError,
    OptimizerResetMaterialProvider, OptimizerResetRequest, OptimizerResetSelection, OptimizerState,
    authenticate_state, cohort_slice,
};

#[path = "reset_plan/generation.rs"]
mod generation;

/// Complete immutable authority and decoded material for one private resident transition.
pub(crate) struct OptimizerResetPlan {
    parameter_plan: ParameterShapePlan,
    model: ModelConfiguration,
    evidence: ResetEvidencePlan<NeuronResetGenerationLedger>,
}

impl OptimizerResetPlan {
    pub(crate) fn next_generation(
        &self,
        configuration: &str,
    ) -> Result<String, OptimizerResetError> {
        generation::derive(self, configuration)
    }
    pub(crate) const fn parameter_plan(&self) -> &ParameterShapePlan {
        &self.parameter_plan
    }

    pub(crate) fn complete_evidence(
        self,
        optimizer_variant: OptimizerVariant,
        next_generation: &str,
    ) -> Result<super::OptimizerResetPublication, OptimizerResetError> {
        let payload = kamerton_contracts::v1::encode_neuron_reset_generation_ledger(
            &self.evidence.advanced_ledger,
        )?;
        Ok(self
            .evidence
            .complete(payload, optimizer_variant, next_generation)?)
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
        authenticate_state(
            &self.parameter_plan,
            &self.model,
            optimizer_variant,
            state,
            generation,
        )?;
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
    current_ledger: &NeuronResetGenerationLedger,
    request: OptimizerResetRequest<'_>,
    material_provider: &Provider,
) -> Result<OptimizerResetPlan, OptimizerResetError>
where
    Source: OptimizerParameterSource + ?Sized,
    Provider: OptimizerResetMaterialProvider + ?Sized,
{
    let _authenticated_configuration = configuration.serialize()?;
    authenticate_reset_authorities(
        configuration,
        request.authorities,
        request.initialization_record,
        "reset request",
        "reset request",
        true,
    )?;
    let parameter_plan = ParameterShapePlan::new(configuration.model_configuration());
    let generation = authenticate_parameters(&parameter_plan, parameter_source)?;
    require_current_state(configuration, current_state, &generation, &request)?;
    let prior_ledger = authenticate_ledger(configuration, current_ledger, &request)?;
    let (advanced_ledger, selections) = advance_ledger(configuration, &prior_ledger, &request)?;
    let provider_request = OptimizerResetMaterialRequest::new(request.authorities, selections);
    let material_result = material_provider.materialize(&provider_request)?;
    let slices = authenticate_material(&parameter_plan, &provider_request, material_result)?;
    if authenticate_parameters(&parameter_plan, parameter_source)? != generation {
        return Err(OptimizerResetError::InvalidAuthority(
            "parameter source changed during reset",
        ));
    }
    Ok(OptimizerResetPlan {
        parameter_plan,
        model: *configuration.model_configuration(),
        evidence: ResetEvidencePlan {
            metadata: OptimizerResetMetadata::from_authorities(request.authorities, generation),
            advanced_ledger,
            slices,
        },
    })
}

fn authenticate_parameters(
    plan: &ParameterShapePlan,
    source: &(impl OptimizerParameterSource + ?Sized),
) -> Result<String, OptimizerResetError> {
    let count = source.parameter_count()?;
    let generation = source.parameter_generation_id()?;
    if count != plan.parameter_count() || !is_lowercase_sha256_hex(&generation) {
        return Err(OptimizerResetError::InvalidAuthority("parameter inventory"));
    }
    for index in 0..count {
        let expected = plan.descriptor(index)?;
        let observed = source.descriptor(index)?;
        if observed.canonical_name() != expected.canonical_name()
            || observed.shape() != expected.shape()
        {
            return Err(OptimizerResetError::InvalidAuthority("parameter inventory"));
        }
    }
    Ok(generation)
}

fn require_current_state<Allocation>(
    configuration: &AdmittedConfiguration,
    state: &OptimizerState<Allocation>,
    generation: &str,
    request: &OptimizerResetRequest<'_>,
) -> Result<(), OptimizerResetError> {
    let optimizer =
        configuration
            .optimizer_configuration()
            .ok_or(OptimizerResetError::InvalidAuthority(
                "optimizer configuration",
            ))?;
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
    authenticate_state(
        &plan,
        configuration.model_configuration(),
        optimizer.optimizer_variant(),
        state,
        generation,
    )?;
    Ok(())
}

fn authenticate_ledger(
    configuration: &AdmittedConfiguration,
    current: &NeuronResetGenerationLedger,
    request: &OptimizerResetRequest<'_>,
) -> Result<NeuronResetGenerationLedger, OptimizerResetError> {
    if !sha256_hex_eq_constant_time(
        &sha256_hex(request.generation_ledger_payload),
        request.authorities.generation_ledger_sha256,
    ) {
        return Err(OptimizerResetError::InvalidAuthority("neuron reset ledger"));
    }
    let decoded = decode_neuron_reset_generation_ledger(request.generation_ledger_payload)?;
    let model = configuration.model_configuration();
    let block_count = u64::try_from(model.block_count())
        .map_err(|_error| OptimizerResetError::ExtentUnrepresentable)?;
    let intermediate_width = u64::try_from(model.intermediate_width())
        .map_err(|_error| OptimizerResetError::ExtentUnrepresentable)?;
    if &decoded != current
        || decoded.initialization_event_identity_sha256()
            != request.authorities.initialization_event_identity_sha256
        || decoded.entries().iter().any(|entry| {
            entry.block_number() >= block_count || entry.intermediate_index() >= intermediate_width
        })
    {
        return Err(OptimizerResetError::InvalidAuthority("neuron reset ledger"));
    }
    Ok(decoded)
}

fn advance_ledger(
    configuration: &AdmittedConfiguration,
    prior: &NeuronResetGenerationLedger,
    request: &OptimizerResetRequest<'_>,
) -> Result<(NeuronResetGenerationLedger, Vec<OptimizerResetSelection>), OptimizerResetError> {
    let model = configuration.model_configuration();
    let (entries, selections) = advance_ledger_selections(
        model,
        prior.entries(),
        request.selected_coordinates,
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
        |coordinate| intermediate_cohort_ordinal(model, coordinate),
        OptimizerResetError::from,
    )?;
    Ok((
        NeuronResetGenerationLedger::new(prior.initialization_event_identity_sha256(), entries)?,
        selections,
    ))
}

pub(super) fn intermediate_cohort_ordinal(
    model: &ModelConfiguration,
    coordinate: super::OptimizerResetCoordinate,
) -> Result<u64, OptimizerResetError> {
    let plan = ParameterShapePlan::new(model);
    let descriptor_index = coordinate
        .block_number()
        .checked_mul(4)
        .and_then(|value| value.checked_add(2))
        .ok_or(OptimizerResetError::ExtentUnrepresentable)?;
    let descriptor = plan.descriptor(descriptor_index)?;
    let slice = cohort_slice(model, &descriptor)?;
    if slice.broadcast() != OptimizerCohortBroadcast::Rows
        || coordinate.intermediate_index()
            >= u64::try_from(slice.count())
                .map_err(|_error| OptimizerResetError::ExtentUnrepresentable)?
    {
        return Err(OptimizerResetError::InvalidSelection);
    }
    u64::try_from(slice.start())
        .ok()
        .and_then(|start| start.checked_add(coordinate.intermediate_index()))
        .ok_or(OptimizerResetError::ExtentUnrepresentable)
}
