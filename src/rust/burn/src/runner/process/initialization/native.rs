//! Complete native initialization checkpoint, with lineage rooted after actual state export.

use super::super::{outcome::execution_failure, parameter_authority::Failure};
use crate::backend_adapter::BurnOptimizerContext;
use crate::engine::{dump_state, initialize_selected_unregistered};
use crate::optimizer::create_state;
use crate::runner::comparison_export::materialize_optimizer_state_tensorpack;
use kamerton_configuration::{
    AdmittedConfiguration, AuthenticatedInitializationInput, InitializationRecord,
    OptimizerStateArtifact, OptimizerStateCompatibility, OptimizerStatePayloadIdentity,
    encode_optimizer_state_artifact,
};
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, NeuronResetGenerationLedger,
    encode_neuron_reset_generation_ledger,
};
use kamerton_cryptography::sha256_hex;

type Products = Vec<(&'static str, Vec<u8>)>;

pub(super) fn prepare(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    input: &AuthenticatedInitializationInput,
) -> Result<Products, Failure> {
    let engine =
        initialize_selected_unregistered(configuration, input).map_err(execution_failure)?;
    let (parameters, identity) = dump_state(&engine).map_err(execution_failure)?.into_parts();
    let parameter_reference = reference(request, "initial_parameters", &parameters)?;
    let mut products = vec![("initial_parameters", parameters)];
    let Some(optimizer) = configuration.optimizer_configuration() else {
        let record = InitializationRecord::create(
            configuration.model_configuration(),
            input,
            parameter_reference,
            identity.parameter_generation_id().as_str(),
            None,
        )
        .map_err(execution_failure)?;
        products.push((
            "initialization_record",
            record.serialize().map_err(execution_failure)?,
        ));
        return Ok(products);
    };
    let context = BurnOptimizerContext::new(&engine).map_err(execution_failure)?;
    let state = create_state(configuration, &context, &context).map_err(execution_failure)?;
    let state = materialize_optimizer_state_tensorpack(&state)
        .map_err(execution_failure)?
        .bytes;
    let record = InitializationRecord::create(
        configuration.model_configuration(),
        input,
        parameter_reference,
        identity.parameter_generation_id().as_str(),
        Some(reference(
            request,
            "initial_optimizer_state_tensorpack",
            &state,
        )?),
    )
    .map_err(execution_failure)?;
    let record_bytes = record.serialize().map_err(execution_failure)?;
    let ledger =
        NeuronResetGenerationLedger::root(&sha256_hex(&record_bytes)).map_err(execution_failure)?;
    let ledger = encode_neuron_reset_generation_ledger(&ledger).map_err(execution_failure)?;
    let descriptor = OptimizerStateArtifact::new(
        configuration.configuration_sha256(),
        OptimizerStateCompatibility::derive(configuration).map_err(execution_failure)?,
        optimizer.optimizer_variant(),
        identity.parameter_generation_id().as_str(),
        OptimizerStatePayloadIdentity::from_bytes(&state).map_err(execution_failure)?,
        OptimizerStatePayloadIdentity::from_bytes(&ledger).map_err(execution_failure)?,
    )
    .map_err(execution_failure)?;
    products.extend([
        ("initialization_record", record_bytes),
        ("initial_optimizer_state_tensorpack", state),
        ("initial_neuron_reset_ledger", ledger),
        (
            "initial_optimizer_state",
            encode_optimizer_state_artifact(&descriptor).map_err(execution_failure)?,
        ),
    ]);
    Ok(products)
}

fn reference(
    request: &EngineRequest,
    name: &str,
    bytes: &[u8],
) -> Result<ArtifactReference, Failure> {
    let output = request
        .expected_outputs()
        .iter()
        .find(|output| output.name() == name)
        .ok_or_else(|| (1, format!("missing {name} declaration")))?;
    Ok(ArtifactReference::new(
        name.into(),
        output.contract_id().into(),
        output.media_type().into(),
        output.path().into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    ))
}
