//! Optimizer-owned reset authentication and complete state/evidence assembly over raw ports.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::NeuronResetGenerationLedger;
use kamerton_dtypes::BlockwiseQ8MomentKind;
use kamerton_host_optimizer::resident::ResidentCohortAgeState;

use super::reset_device_port::{OptimizerResetDevicePort, ResetAgeRequest};
use super::{
    OptimizerCohortAgeState, OptimizerMomentState, OptimizerParameterSource, OptimizerResetError,
    OptimizerResetMaterialProvider, OptimizerResetPublication, OptimizerResetRequest,
    OptimizerState, OptimizerStateTensor, authenticate_reset, authenticated_codebook,
};

#[path = "resident_reset/parameter.rs"]
mod parameter;

/// Complete private resident parameter, optimizer-state and reset-publication candidate.
#[derive(Debug)]
pub struct OptimizerResetCandidate<Allocation, Registry> {
    parameter_registry: Registry,
    optimizer_state: OptimizerState<Allocation>,
    publication: OptimizerResetPublication,
}

impl<Allocation, Registry> OptimizerResetCandidate<Allocation, Registry> {
    /// Returns the complete fresh parameter generation without transferring ownership.
    #[must_use]
    pub const fn parameter_registry(&self) -> &Registry {
        &self.parameter_registry
    }

    /// Returns the complete fresh optimizer state without transferring ownership.
    #[must_use]
    pub const fn optimizer_state(&self) -> &OptimizerState<Allocation> {
        &self.optimizer_state
    }

    /// Returns the advanced continuity ledger and immutable reset event.
    #[must_use]
    pub const fn publication(&self) -> &OptimizerResetPublication {
        &self.publication
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        Registry,
        OptimizerState<Allocation>,
        OptimizerResetPublication,
    ) {
        (
            self.parameter_registry,
            self.optimizer_state,
            self.publication,
        )
    }
}

pub(crate) fn execute_reset<Source, Port, Provider>(
    configuration: &AdmittedConfiguration,
    source: &Source,
    current_state: &OptimizerState<Port::Allocation>,
    current_ledger: &NeuronResetGenerationLedger,
    request: OptimizerResetRequest<'_>,
    material_provider: &Provider,
    port: &Port,
) -> Result<OptimizerResetCandidate<Port::Allocation, Port::Registry>, OptimizerResetError>
where
    Source: OptimizerParameterSource + ?Sized,
    Port: OptimizerResetDevicePort,
    Provider: OptimizerResetMaterialProvider + ?Sized,
{
    let plan = authenticate_reset(
        configuration,
        source,
        current_state,
        current_ledger,
        request,
        material_provider,
    )?;
    let cohorts = kamerton_host_optimizer::reset::selected_cohorts(
        kamerton_host_optimizer::resident::cohort_count(configuration.model_configuration())?,
        plan.slices(),
    )?;
    let selected_cohorts = port.upload_selection(cohorts)?;
    let (ages, age_status) = transition_ages(port, current_state, selected_cohorts)?;
    let codebooks = codebooks_if_required(port, current_state)?;
    let parameters =
        parameter::transition_parameters(port, current_state, &plan, codebooks.as_ref())?;
    let generation = plan.next_generation(configuration.configuration_sha256())?;
    let parameter_registry = port.complete(
        age_status,
        parameters.statuses,
        ages.update_count().allocation(),
        ages.update_count_value(),
        parameters.parameters,
        generation,
    )?;
    let optimizer =
        configuration
            .optimizer_configuration()
            .ok_or(OptimizerResetError::InvalidAuthority(
                "optimizer configuration",
            ))?;
    let generation = port.generation(&parameter_registry);
    let optimizer_state = OptimizerState::new(
        optimizer.optimizer_variant(),
        parameters.states,
        ages,
        generation.to_owned(),
    );
    plan.validate_candidate(optimizer.optimizer_variant(), &optimizer_state, generation)?;
    let publication = plan.complete_evidence(optimizer.optimizer_variant(), generation)?;
    Ok(OptimizerResetCandidate {
        parameter_registry,
        optimizer_state,
        publication,
    })
}

fn transition_ages<Port: OptimizerResetDevicePort>(
    port: &Port,
    state: &OptimizerState<Port::Allocation>,
    selected: Port::Selection,
) -> Result<(OptimizerCohortAgeState<Port::Allocation>, Port::Status), OptimizerResetError> {
    let current = state.cohort_ages();
    let observed = port.reset_ages(
        ResetAgeRequest {
            first: current.first_beta_product().allocation(),
            second: current.second_beta_product().allocation(),
            count: current.update_count().allocation(),
            expected_count: current.update_count_value(),
        },
        selected,
    )?;
    let ages = OptimizerCohortAgeState::new(
        ResidentCohortAgeState::new(
            current.cohort_count(),
            OptimizerStateTensor::new(
                current.first_beta_product().descriptor().clone(),
                observed.first_beta_product,
            ),
            OptimizerStateTensor::new(
                current.second_beta_product().descriptor().clone(),
                observed.second_beta_product,
            ),
            OptimizerStateTensor::new(
                current.update_count().descriptor().clone(),
                observed.update_count,
            ),
        ),
        current.update_count_value(),
    );
    Ok((ages, observed.status))
}

fn codebooks_if_required<Port: OptimizerResetDevicePort>(
    port: &Port,
    current_state: &OptimizerState<Port::Allocation>,
) -> Result<Option<Port::Codebooks>, OptimizerResetError> {
    let codebooks = if current_state.parameter_states().iter().any(|parameter| {
        matches!(
            parameter.first_moment(),
            OptimizerMomentState::BlockwiseQ8(_)
        )
    }) {
        let signed = authenticated_codebook(BlockwiseQ8MomentKind::First)?;
        let unsigned = authenticated_codebook(BlockwiseQ8MomentKind::Second)?;
        Some(port.codebooks(&signed, &unsigned)?)
    } else {
        None
    };
    Ok(codebooks)
}
