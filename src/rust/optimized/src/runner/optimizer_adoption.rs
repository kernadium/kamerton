//! Complete native optimizer candidates and paired infallible engine/state adoption.

use super::composition_error::CompositionError;
use crate::engine::{Engine, Gradients, Parameters};
use kamerton_configuration::{AdmittedConfiguration, InitializationRecord, ParameterShapePlan};
use kamerton_cryptography::Sha256;
use kamerton_host_optimizer as optimizer;
use kamerton_host_parameters::ParameterGenerationId;
use kamerton_host_runner::parameter_adapters::RegistryParameterSource;
use optimizer::{
    OptimizerFreezeSelection, OptimizerStateAndLedger, OptimizerStateArtifactPayloads,
    OptimizerStateBindings, ParallelOptimizerStepInputs,
};

impl Engine {
    /// Constructs fresh optimizer state only under the exact ordinary initialization lineage.
    ///
    /// # Errors
    /// Refuses a noninitial generation, source artifact, policy, or training-lineage mismatch.
    pub fn initialize_optimizer(
        &self,
        initialization: &InitializationRecord,
    ) -> Result<OptimizerStateAndLedger, CompositionError> {
        if initialization.parameter_generation_id() != self.parameters.registry.generation_id() {
            return Err(CompositionError::Authority);
        }
        let parameters = self.parameters.dump()?;
        require_artifact(initialization.parameter_tensorpack(), parameters.bytes())?;
        let plan = ParameterShapePlan::new(&self.model());
        let policy = self
            .configuration
            .optimizer_configuration()
            .ok_or(CompositionError::Authority)?;
        let source = RegistryParameterSource::new(&self.parameters.registry);
        let state = optimizer::create_state(policy, &plan, &source)?;
        let bindings = OptimizerStateBindings::new(&plan, &self.configuration, &source)?;
        let bytes = optimizer::dump_state_tensorpack(&bindings, &state)?;
        require_artifact(
            initialization
                .initial_state_tensorpack()
                .ok_or(CompositionError::Authority)?,
            &bytes,
        )?;
        let candidate = OptimizerStateAndLedger::new(
            state,
            optimizer::NeuronResetGenerationLedger::root(&initialization.sha256()?)?,
        );
        require_optimizer(
            &self.parameters,
            &candidate,
            &self.configuration,
            initialization,
        )?;
        Ok(candidate)
    }

    /// Authenticates complete optimizer members against current live masters and initialization.
    ///
    /// # Errors
    /// Refuses artifact, continuation, inventory, generation, or lineage mismatches.
    pub fn restore_optimizer(
        &self,
        payloads: &OptimizerStateArtifactPayloads,
        descriptor_byte_count: u64,
        descriptor_sha256: &str,
        initialization: &InitializationRecord,
    ) -> Result<OptimizerStateAndLedger, CompositionError> {
        let plan = ParameterShapePlan::new(&self.model());
        let source = RegistryParameterSource::new(&self.parameters.registry);
        let bindings = OptimizerStateBindings::new(&plan, &self.configuration, &source)?;
        Ok(optimizer::load_state(
            &bindings,
            payloads,
            descriptor_byte_count,
            descriptor_sha256,
            initialization,
        )?)
    }

    /// Projects complete optimizer members only after authenticating current live continuation.
    ///
    /// # Errors
    /// Refuses policy, generation, lineage, state-domain, allocation, or encoding mismatches.
    pub fn dump_optimizer(
        &self,
        current: &OptimizerStateAndLedger,
        initialization: &InitializationRecord,
    ) -> Result<OptimizerStateArtifactPayloads, CompositionError> {
        let plan = ParameterShapePlan::new(&self.model());
        let source = RegistryParameterSource::new(&self.parameters.registry);
        let bindings = OptimizerStateBindings::new(&plan, &self.configuration, &source)?;
        Ok(optimizer::dump_state(&bindings, current, initialization)?)
    }

    /// Applies generation-bound native gradients and adopts both owners only after all checks.
    ///
    /// # Errors
    /// Every stale phase, configuration, numeric, freeze, or staging refusal preserves both owners.
    pub fn apply_optimizer(
        &mut self,
        current: &mut OptimizerStateAndLedger,
        gradients: &Gradients,
        freeze: &OptimizerFreezeSelection,
        initialization: &InitializationRecord,
    ) -> Result<(), CompositionError> {
        if gradients.configuration_sha256 != self.configuration.configuration_sha256()
            || gradients.generation != self.parameters.registry.generation_id()
            || gradients.plan.model_configuration() != &self.model()
        {
            return Err(CompositionError::Authority);
        }
        require_optimizer_authority(
            &self.parameters,
            current,
            &self.configuration,
            initialization,
        )?;
        let plan = ParameterShapePlan::new(&self.model());
        let policy = self
            .configuration
            .optimizer_configuration()
            .ok_or(CompositionError::Authority)?;
        let generation = resident_transaction_generation(
            self.configuration.configuration_sha256(),
            self.parameters.registry.generation_id(),
            current.optimizer_state().cohort_ages().update_count(),
            gradients,
            &initialization.serialize()?,
            freeze,
        )?;
        let current_slices: Vec<&[f32]> = self
            .parameters
            .registry
            .entries()
            .iter()
            .map(|entry| entry.values())
            .collect();
        let gradient_slices: Vec<&[f32]> = gradients.values.iter().map(Vec::as_slice).collect();
        let execution = &self.execution;
        let stepped = optimizer::apply_step_parallel(
            ParallelOptimizerStepInputs {
                plan: &plan,
                configuration: policy,
                current_generation_id: self.parameters.registry.generation_id(),
                current_parameters: &current_slices,
                gradients: &gradient_slices,
                current_state: current.optimizer_state(),
                freeze_selection: freeze,
                next_generation_id: generation.as_str().to_owned(),
                worker_count: execution.workers,
            },
            |jobs| execute_optimizer_jobs(execution, jobs),
        )?;
        let parameters = self.parameters.next(generation, stepped.next_parameters)?;
        let next = OptimizerStateAndLedger::new(
            stepped.next_state,
            current.neuron_reset_generation_ledger().clone(),
        );
        require_optimizer_authority(&parameters, &next, &self.configuration, initialization)?;
        let prepared =
            crate::engine::PreparedCompute::new(&parameters, self.profile, &self.execution)?;
        // All fallible work is complete; Rust's exclusive borrows exclude an intervening mutation.
        self.adopt_prepared(parameters, prepared);
        *current = next;
        Ok(())
    }
}

fn execute_optimizer_jobs(
    execution: &crate::kernels::MatrixProductExecution,
    jobs: Vec<optimizer::OptimizerParallelJob<'_>>,
) -> Result<(), optimizer::OptimizerStepError> {
    if jobs.len() <= 1 {
        for job in jobs {
            job();
        }
        return Ok(());
    }
    execution
        .executor
        .as_ref()
        .ok_or(optimizer::OptimizerStepError::WorkerFailure)?
        .execute(jobs)
        .map_err(|_| optimizer::OptimizerStepError::WorkerFailure)
}

fn with_optimizer_bindings(
    parameters: &Parameters,
    configuration: &AdmittedConfiguration,
    check: impl FnOnce(&OptimizerStateBindings<'_>) -> Result<(), optimizer::OptimizerStateCodecError>,
) -> Result<(), CompositionError> {
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let source = RegistryParameterSource::new(&parameters.registry);
    let bindings = OptimizerStateBindings::new(&plan, configuration, &source)?;
    check(&bindings)?;
    Ok(())
}

fn require_optimizer_authority(
    parameters: &Parameters,
    current: &OptimizerStateAndLedger,
    configuration: &AdmittedConfiguration,
    initialization: &InitializationRecord,
) -> Result<(), CompositionError> {
    with_optimizer_bindings(parameters, configuration, |bindings| {
        optimizer::require_live_state_authority(bindings, current, initialization)
    })
}

/// PROTOCOL-001 phase-identity transaction generation without full-model payload hashing.
/// Exact master and optimizer content SHA-256 digests are computed at external artifact boundaries.
fn resident_transaction_generation(
    configuration_sha256: &str,
    source_generation: &str,
    update_count: u64,
    gradients: &Gradients,
    initialization_bytes: &[u8],
    freeze: &OptimizerFreezeSelection,
) -> Result<ParameterGenerationId, CompositionError> {
    let mut digest = Sha256::new();
    digest.update(b"kamerton:rust_optimized:optimizer-transaction:2\0");
    for field in [
        configuration_sha256.as_bytes(),
        source_generation.as_bytes(),
        initialization_bytes,
    ] {
        append_framed(&mut digest, field);
    }
    digest.update(&update_count.to_le_bytes());
    for (byte_count, sha256) in [
        (gradients.input.byte_count, gradients.input.sha256.as_str()),
        (
            gradients.target.byte_count,
            gradients.target.sha256.as_str(),
        ),
    ] {
        digest.update(&byte_count.to_le_bytes());
        append_framed(&mut digest, sha256.as_bytes());
    }
    digest.update(&(freeze.frozen_cohort_ordinals().len() as u64).to_le_bytes());
    for ordinal in freeze.frozen_cohort_ordinals() {
        digest.update(&ordinal.to_le_bytes());
    }
    ParameterGenerationId::parse(digest.finalize_hex()).map_err(|_| CompositionError::Authority)
}

fn append_framed(digest: &mut Sha256, value: &[u8]) {
    digest.update(&(value.len() as u64).to_le_bytes());
    digest.update(value);
}

pub(super) fn require_optimizer(
    parameters: &Parameters,
    current: &OptimizerStateAndLedger,
    configuration: &AdmittedConfiguration,
    initialization: &InitializationRecord,
) -> Result<(), CompositionError> {
    with_optimizer_bindings(parameters, configuration, |bindings| {
        optimizer::require_live_state(bindings, current, initialization)
    })
}

fn require_artifact(
    reference: &kamerton_contracts::v1::ArtifactReference,
    bytes: &[u8],
) -> Result<(), CompositionError> {
    if reference.byte_count() != bytes.len().to_string()
        || reference.sha256() != kamerton_cryptography::sha256_hex(bytes)
    {
        return Err(CompositionError::Authority);
    }
    Ok(())
}

#[cfg(test)]
mod when_optimizer_jobs_are_dispatched_tests {
    use super::execute_optimizer_jobs;
    use crate::kernels::MatrixProductExecution;
    use kamerton_host_optimizer::OptimizerStepError;

    #[test]
    fn should_return_worker_failure_when_parallel_optimizer_jobs_lack_an_executor() {
        // Given: an execution configuration with no worker pool executor and two parallel jobs.
        let execution = MatrixProductExecution {
            workers: 2,
            minimum_work_per_worker: 1,
            executor: None,
            output_lanes: None,
            completed_products: None,
        };
        let jobs: Vec<kamerton_host_optimizer::OptimizerParallelJob<'_>> =
            vec![Box::new(|| {}), Box::new(|| {})];

        // When: parallel optimizer job dispatch runs without a pool executor.
        let result = execute_optimizer_jobs(&execution, jobs);

        // Then: dispatch refuses fail-closed with WorkerFailure instead of spawning ad-hoc threads.
        assert_eq!(result, Err(OptimizerStepError::WorkerFailure));
    }
}
