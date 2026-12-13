//! Native `rust_educational` BF16 optimizer phase execution feeding the ONE canonical judge.

use kamerton_cryptography::sha256_hex;
use kamerton_educational::configuration::{
    AdmittedConfiguration, InitializationRecord, ParameterShapePlan,
};
use kamerton_educational::engine::{self, EngineStateArtifact, ParameterGenerationId};
use kamerton_educational::optimizer::{
    self, OptimizerStateAndLedger, OptimizerStateArtifactPayloads, OptimizerStateBindings,
    OptimizerStepRequest,
};
use kamerton_host_runner::gradient_source::SnapshotGradients;
use kamerton_host_runner::parameter_adapters::{
    NativeParameterTransaction, RegistryParameterSource, completed_values,
};
use kamerton_host_runner::training_freeze;
use kamerton_tensorpack::encode_tensorpack;

use super::admit_bf16_configuration;
use crate::stored_answer_suite::tensorpack::fp32_record;
use crate::stored_answer_suite::{
    GoldenCaseManifest, JudgmentEnforcement, SliceReport, TargetedRole, evaluate_optimizer_payloads,
};

/// Bit-deterministic native optimizer phase bundle `[parameters, descriptor, state, ledger]`.
#[derive(Clone, Debug)]
pub(crate) struct NativeOptimizerPhaseOutput {
    pub(crate) members: [Vec<u8>; 4],
}

/// Evaluates all BF16 optimizer phases of a scenario natively and judges them canonically.
pub(crate) fn evaluate_scenario_optimizer(
    context: &GoldenCaseManifest,
    apply_numbers: &[u64],
) -> Result<SliceReport, String> {
    let mut outcomes = Vec::new();
    let mut exact_failures = Vec::new();
    for &apply_number in apply_numbers {
        let observed = execute_native_optimizer_phase(context, apply_number)?;
        let report = evaluate_optimizer_payloads(
            context,
            apply_number,
            &observed.members,
            JudgmentEnforcement::EnforcePassing,
        )?;
        outcomes.extend(report.outcomes);
        exact_failures.extend(report.exact_failures);
    }
    Ok(SliceReport {
        roster_id: context.roster_id.clone(),
        outcomes,
        exact_failures,
    })
}

/// Runs and canonically judges an unmutated optimizer baseline, confirming required roles pass.
pub(crate) fn verified_optimizer_baseline(
    context: &GoldenCaseManifest,
    apply_number: u64,
    required_roles: &[TargetedRole],
) -> Result<NativeOptimizerPhaseOutput, String> {
    let baseline = execute_native_optimizer_phase(context, apply_number)?;
    let report = evaluate_optimizer_payloads(
        context,
        apply_number,
        &baseline.members,
        JudgmentEnforcement::EnforcePassing,
    )?;
    for target in required_roles {
        if !report.role_passed(target.family, target.role) {
            return Err(format!(
                "baseline optimizer role {}/{} failed",
                target.family, target.role
            ));
        }
    }
    Ok(baseline)
}

/// Executes one BF16 optimizer phase twice natively and verifies bit-identical four-member bundles.
pub(crate) fn execute_native_optimizer_phase(
    context: &GoldenCaseManifest,
    apply_number: u64,
) -> Result<NativeOptimizerPhaseOutput, String> {
    let first = run_native_optimizer_phase_once(context, apply_number)?;
    let second = run_native_optimizer_phase_once(context, apply_number)?;
    if first.members != second.members {
        return Err(format!(
            "rust_educational optimizer phase {}/apply{apply_number:02} is not bit-deterministic",
            context.roster_id
        ));
    }
    Ok(first)
}

struct LoadedOptimizerPhase {
    configuration: AdmittedConfiguration,
    initialization: InitializationRecord,
    engine: engine::InitializedEngine,
    current_state: OptimizerStateAndLedger,
}

fn load_starting_engine_and_optimizer(
    context: &GoldenCaseManifest,
    prefix: &str,
) -> Result<LoadedOptimizerPhase, String> {
    let configuration = admit_bf16_configuration(context)?;
    let starting =
        context.load_optimizer_starting_artifacts(prefix, configuration.model_configuration())?;
    let generation_id = ParameterGenerationId::parse(&starting.parameter_generation_id)
        .map_err(|error| error.to_string())?;
    let mut engine = engine::capture_parameters(
        configuration.model_configuration(),
        &starting.parameters.bytes,
        starting.parameters.bytes.len() as u64,
        &starting.parameters.digest_sha256,
    )
    .map_err(|error| error.to_string())?;
    let parameter_artifact = EngineStateArtifact::new(
        starting.parameters.bytes.len() as u64,
        starting.parameters.digest_sha256,
        generation_id,
        engine
            .parameter_registry()
            .parameter_fingerprint_sha256()
            .to_owned(),
    )
    .map_err(|error| error.to_string())?;
    engine::load_state(
        &mut engine,
        configuration.model_configuration(),
        &starting.parameters.bytes,
        &parameter_artifact,
    )
    .map_err(|error| error.to_string())?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let source = RegistryParameterSource::new(engine.parameter_registry());
    let bindings = OptimizerStateBindings::new(&plan, &configuration, &source)
        .map_err(|error| error.to_string())?;
    let starting_payloads = OptimizerStateArtifactPayloads::capture(
        &starting.descriptor.bytes,
        &starting.state_tensorpack.bytes,
        &starting.ledger.bytes,
    )
    .map_err(|error| error.to_string())?;
    let current_state = optimizer::load_state(
        &bindings,
        &starting_payloads,
        starting.descriptor.bytes.len() as u64,
        &starting.descriptor.digest_sha256,
        &starting.initialization,
    )
    .map_err(|error| error.to_string())?;
    Ok(LoadedOptimizerPhase {
        configuration,
        initialization: starting.initialization,
        engine,
        current_state,
    })
}

fn run_native_optimizer_phase_once(
    context: &GoldenCaseManifest,
    apply_number: u64,
) -> Result<NativeOptimizerPhaseOutput, String> {
    let prefix = format!("apply{apply_number:02}");
    let loaded = load_starting_engine_and_optimizer(context, &prefix)?;
    let optimizer_policy = loaded
        .configuration
        .optimizer_configuration()
        .ok_or("optimizer configuration absent")?;
    let gradient_artifact =
        context.load_artifact(&format!("{prefix}_expected_gradient_snapshot"))?;
    let freeze_artifact = context.load_artifact(&format!("{prefix}_freeze_selection"))?;
    let plan = ParameterShapePlan::new(loaded.configuration.model_configuration());
    let source = RegistryParameterSource::new(loaded.engine.parameter_registry());
    let gradients = SnapshotGradients::admit(
        plan,
        loaded.engine.parameter_generation_id().to_owned(),
        &gradient_artifact.bytes,
    )
    .map_err(|error| error.to_string())?;
    let freeze =
        training_freeze::admit(&freeze_artifact.bytes, &plan).map_err(|error| error.to_string())?;
    let next_generation = sha256_hex(
        format!(
            "stored-answer-next-generation:{}:{prefix}",
            context.roster_id
        )
        .as_bytes(),
    );
    let transaction =
        NativeParameterTransaction::new(plan, loaded.engine.parameter_registry(), next_generation)
            .map_err(|error| error.to_string())?;
    let candidate = optimizer::apply_step(
        &plan,
        optimizer_policy,
        OptimizerStepRequest::new(
            &source,
            &gradients.source(),
            loaded.current_state.optimizer_state(),
            &freeze,
        ),
        Box::new(transaction),
    )
    .map_err(|error| error.to_string())?;
    let (updated_source, next_state) = candidate.into_parts();
    let updated_values =
        completed_values(&plan, updated_source.as_ref()).map_err(|error| error.to_string())?;
    let next_parameters = encode_parameter_tensorpack(&plan, &updated_values)?;
    let next_state_and_ledger = OptimizerStateAndLedger::new(
        next_state,
        loaded
            .current_state
            .neuron_reset_generation_ledger()
            .clone(),
    );
    let next_bindings =
        OptimizerStateBindings::new(&plan, &loaded.configuration, updated_source.as_ref())
            .map_err(|error| error.to_string())?;
    let (next_descriptor, next_state_tensorpack, next_ledger) = optimizer::dump_state(
        &next_bindings,
        &next_state_and_ledger,
        &loaded.initialization,
    )
    .map_err(|error| error.to_string())?
    .into_parts();
    Ok(NativeOptimizerPhaseOutput {
        members: [
            next_parameters,
            next_descriptor,
            next_state_tensorpack,
            next_ledger,
        ],
    })
}

fn encode_parameter_tensorpack(
    plan: &ParameterShapePlan,
    values: &[Vec<f32>],
) -> Result<Vec<u8>, String> {
    let mut records = Vec::with_capacity(values.len());
    for (ordinal, parameter_values) in values.iter().enumerate() {
        let descriptor = plan
            .descriptor(ordinal as u64)
            .map_err(|error| error.to_string())?;
        records.push(fp32_record(
            descriptor.canonical_name(),
            descriptor.shape().dimensions(),
            parameter_values,
        )?);
    }
    encode_tensorpack(records).map_err(|error| error.to_string())
}
