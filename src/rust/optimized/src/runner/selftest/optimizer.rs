//! Eight independently resumed actual rust_optimized host applies, never graph work or a peer-route verdict.

use crate::engine::{Engine, GradientAuthority, Parameters};
use kamerton_configuration::{
    AdmittedConfiguration, InitializationRecord, OptimizerVariant, ParameterShapePlan,
};
use kamerton_contracts::v1::{ExecutionConfiguration, ProtocolJsonValue};
use kamerton_host_optimizer::OptimizerStateArtifactPayloads;
use kamerton_host_parameters::ParameterGenerationId;
use kamerton_host_runner::selftest::{
    artifacts::RetainedArtifact,
    fixtures::{FixtureInventory, field, json, text},
};

#[cfg(test)]
mod elementary_reference_store;
#[cfg(test)]
mod qualification_setup;
#[cfg(test)]
mod when_elementary_reference_is_kept_tests;
#[cfg(all(test, feature = "qualification"))]
mod when_optimizer_elementary_operations_are_observed_tests;
#[cfg(test)]
mod when_qualification_setup_is_validated_tests;
#[cfg(test)]
mod when_retained_optimizer_is_qualified_tests;

pub(super) fn execute(
    inventory: &FixtureInventory,
    declaration: &ProtocolJsonValue,
    execution: &ExecutionConfiguration,
) -> Result<Vec<Vec<u8>>, String> {
    let manifests = super::sources::manifests(inventory, declaration, 2)?;
    let mut outputs = Vec::new();
    for (reference, variant) in manifests.iter().zip([
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ]) {
        let manifest = reference;
        let configuration = super::sources::configuration(inventory, manifest, execution)?;
        if configuration
            .optimizer_configuration()
            .ok_or("optimizer absent")?
            .optimizer_variant()
            != variant
        {
            return Err("retained optimizer variant order differs".into());
        }
        for index in 1..=4 {
            let [parameters, _, state, _] = apply(inventory, manifest, &configuration, index)?;
            outputs.extend([parameters, state]);
        }
    }
    Ok(outputs)
}

fn apply(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    configuration: &AdmittedConfiguration,
    index: u64,
) -> Result<[Vec<u8>; 4], String> {
    let leaf =
        |suffix| RetainedArtifact::load(inventory, manifest, &format!("apply{index:02}_{suffix}"));
    let descriptor = leaf("starting_optimizer_state")?;
    let tensorpack = leaf("starting_optimizer_state_tensorpack")?;
    let ledger = leaf("starting_neuron_reset_ledger")?;
    let parameters = starting_parameters(inventory, manifest, configuration, index, &descriptor)?;
    let configuration_bytes = configuration
        .serialize()
        .map_err(|error| error.to_string())?;
    let admitted = AdmittedConfiguration::admit(
        &configuration_bytes,
        configuration_bytes.len() as u64,
        configuration.configuration_sha256(),
    )
    .map_err(|error| error.to_string())?;
    let mut engine = crate::runner::compose_engine(parameters, admitted, 1)
        .map_err(|error| error.to_string())?;
    let initialization = RetainedArtifact::load(inventory, manifest, "initialization_record")?;
    let initialization = InitializationRecord::admit(
        &initialization.bytes,
        initialization.bytes.len() as u64,
        initialization.reference.sha256(),
        configuration.model_configuration(),
    )
    .map_err(|error| error.to_string())?;
    let payloads = OptimizerStateArtifactPayloads::capture(
        &descriptor.bytes,
        &tensorpack.bytes,
        &ledger.bytes,
    )
    .map_err(|error| error.to_string())?;
    let mut state = engine
        .restore_optimizer(
            &payloads,
            descriptor.bytes.len() as u64,
            descriptor.reference.sha256(),
            &initialization,
        )
        .map_err(|error| error.to_string())?;
    if state.optimizer_state().cohort_ages().update_count() != index - 1 {
        return Err("retained optimizer starting count differs".into());
    }
    update(
        inventory,
        manifest,
        index,
        &mut engine,
        &mut state,
        &initialization,
    )?;
    if state.optimizer_state().cohort_ages().update_count() != index {
        return Err("actual optimizer observed count differs".into());
    }
    let parameters = engine
        .parameters()
        .dump()
        .map_err(|error| error.to_string())?
        .into_parts()
        .0;
    let (descriptor, state, ledger) = engine
        .dump_optimizer(&state, &initialization)
        .map_err(|error| error.to_string())?
        .into_parts();
    Ok([parameters, descriptor, state, ledger])
}

fn update(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    index: u64,
    engine: &mut Engine,
    state: &mut kamerton_host_optimizer::OptimizerStateAndLedger,
    initialization: &InitializationRecord,
) -> Result<(), String> {
    let input = RetainedArtifact::load(inventory, manifest, "logical_input")?;
    let target = RetainedArtifact::load(inventory, manifest, "logical_target")?;
    let payload = RetainedArtifact::load(
        inventory,
        manifest,
        &format!("apply{index:02}_expected_gradient_snapshot"),
    )?;
    let input_reference = super::sources::role(&input, "input");
    let target_reference = super::sources::role(&target, "target");
    let payload_reference = super::sources::role(&payload, "gradient_snapshot");
    let gradients = engine
        .capture_gradients(
            &payload.bytes,
            GradientAuthority {
                configuration_sha256: engine.configuration().configuration_sha256(),
                generation: engine.parameters().registry().generation_id(),
                fingerprint: engine
                    .parameters()
                    .verified_fingerprint_sha256()
                    .map_err(|error| error.to_string())?,
                payload: &payload_reference,
                input: &input_reference,
                target: &target_reference,
                batch_identity: input_reference.sha256(),
            },
        )
        .map_err(|error| error.to_string())?;
    let freeze = RetainedArtifact::load(
        inventory,
        manifest,
        &format!("apply{index:02}_freeze_selection"),
    )?;
    let freeze = kamerton_host_runner::training_freeze::admit(
        &freeze.bytes,
        &ParameterShapePlan::new(&engine.model()),
    )
    .map_err(|error| error.to_string())?;
    engine
        .apply_optimizer(state, &gradients, &freeze, initialization)
        .map_err(|error| error.to_string())
}

fn starting_parameters(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    configuration: &AdmittedConfiguration,
    index: u64,
    descriptor: &RetainedArtifact,
) -> Result<Parameters, String> {
    let parameters = RetainedArtifact::load(
        inventory,
        manifest,
        &format!("apply{index:02}_starting_parameters"),
    )?;
    let generation = text(field(&json(&descriptor.bytes)?, "parameter_generation_id")?)?.to_owned();
    Parameters::from_registry(
        *configuration.model_configuration(),
        kamerton_host_parameters::capture_parameter_state(
            configuration.model_configuration(),
            &parameters.bytes,
            parameters.bytes.len() as u64,
            parameters.reference.sha256(),
        )
        .map_err(|error| error.to_string())?
        .with_generation(
            ParameterGenerationId::parse(generation).map_err(|error| error.to_string())?,
        ),
    )
    .map_err(|error| error.to_string())
}
