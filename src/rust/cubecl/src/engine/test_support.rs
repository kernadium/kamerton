//! Shared authenticated configuration and fixed-parameter CPU fixtures for rust_cubecl engine tests.

use cubecl::prelude::Client;
use kamerton_configuration::test_support::GRAPH_ONLY;
use kamerton_configuration::{
    AdmittedConfiguration, GraphParameterRole, LossIdentity, OptimizerConfiguration,
    OptimizerVariant, ParameterKind, ParameterShapePlan, configuration_sha256, parse_configuration,
    validate_configuration,
};
use std::error::Error;

use super::InitializedCubeClEngine;
use super::registry::{CubeClParameterGenerationId, CubeClParameterRegistry, HostParameter};
use crate::optimizer::OptimizerStateError;
use crate::{CubeClOptimizerAllocationPort, CubeClOptimizerState};

/// Returns a fixed runner-supplied next generation for a native optimizer-step test.
pub(crate) fn next_generation(label: &str) -> Result<CubeClParameterGenerationId, Box<dyn Error>> {
    CubeClParameterGenerationId::parse(&kamerton_cryptography::sha256_hex(label.as_bytes()))
        .ok_or_else(|| "a SHA-256 spelling is a valid generation".into())
}

pub(crate) fn initialization_input(
    seed: u64,
) -> Result<kamerton_configuration::AuthenticatedInitializationInput, Box<dyn Error>> {
    let bytes = format!("{{\"parameter_seed\":\"0x{seed:016x}\"}}");
    Ok(
        kamerton_configuration::AuthenticatedInitializationInput::admit(
            bytes.as_bytes(),
            bytes.len() as u64,
            &configuration_sha256(bytes.as_bytes()),
        )?,
    )
}

pub(crate) fn initialization_configuration(
    configuration: &AdmittedConfiguration,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let record = kamerton_configuration::ConfigurationRecord::new(
        *configuration.model_configuration(),
        configuration.optimizer_configuration().copied(),
        configuration.execution_configuration().clone(),
        None,
    );
    let bytes = kamerton_configuration::serialize_configuration(&record)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &configuration_sha256(&bytes),
    )?)
}

pub(crate) fn initialization_record(
    configuration: &AdmittedConfiguration,
    generation: &str,
) -> Result<kamerton_configuration::InitializationRecord, Box<dyn Error>> {
    // Synthetic authenticated lineage metadata for native owner tests; not a process artifact proof.
    let reference = |name: &str| {
        kamerton_contracts::v1::ArtifactReference::new(
            name.into(),
            "kamerton:tensorpack:1.0".into(),
            "application/vnd.kamerton.tensorpack.v1".into(),
            format!("{name}.tpk").into(),
            "1".into(),
            "0".repeat(64).into(),
        )
    };
    Ok(kamerton_configuration::InitializationRecord::create(
        configuration.model_configuration(),
        &initialization_input(0)?,
        reference("initial_parameters"),
        generation,
        Some(reference("initial_optimizer_state_tensorpack")),
    )?)
}

pub(super) fn optimizer_configuration(
    variant: OptimizerVariant,
) -> Result<OptimizerConfiguration, Box<dyn Error>> {
    Ok(OptimizerConfiguration::new(
        variant, 0.001, 0.9, 0.95, 1.0e-8, 0.1,
    )?)
}

pub(super) fn create_optimizer_state(
    engine: &InitializedCubeClEngine,
    optimizer: &OptimizerConfiguration,
) -> Result<CubeClOptimizerState, OptimizerStateError> {
    let allocation_port = CubeClOptimizerAllocationPort::new(engine);
    crate::optimizer::create_state(
        optimizer,
        &engine.model_configuration(),
        engine.parameter_registry(),
        &allocation_port,
    )
}

pub(crate) fn configuration(
    input_width: i32,
    model_width: i32,
    intermediate_width: i32,
    block_count: i32,
    output_width: i32,
    output_bias: bool,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    configuration_with_loss(
        input_width,
        model_width,
        intermediate_width,
        block_count,
        output_width,
        output_bias,
        LossIdentity::MeanSquaredError,
    )
}

/// Returns the complete binary32 graph configuration the host tests are written against.
pub(super) fn configuration_with_loss(
    input_width: i32,
    model_width: i32,
    intermediate_width: i32,
    block_count: i32,
    output_width: i32,
    output_bias: bool,
    loss_identity: LossIdentity,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let shape = GraphShape {
        input_width,
        model_width,
        intermediate_width,
        block_count,
        output_width,
        output_bias,
    };
    let payload = String::from_utf8(graph_payload(shape, loss_identity))?
        .replacen(
            "\"compute_dtype\":\"bf16\"",
            "\"compute_dtype\":\"fp32\"",
            1,
        )
        .replacen(
            "\"configuration_id\":\"scen001_benign_mse_output_bias_bf16\"",
            "\"configuration_id\":\"scen001_benign_mse_output_bias_fp32\"",
            1,
        )
        .replacen(
            "\"storage_dtype\":\"bf16\"",
            "\"storage_dtype\":\"fp32\"",
            1,
        )
        .into_bytes();
    admit(&payload)
}

/// Returns the same graph configuration with bf16 compute and storage.
pub(super) fn bfloat16_configuration_with_loss(
    input_width: i32,
    model_width: i32,
    intermediate_width: i32,
    block_count: i32,
    output_width: i32,
    output_bias: bool,
    loss_identity: LossIdentity,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let shape = GraphShape {
        input_width,
        model_width,
        intermediate_width,
        block_count,
        output_width,
        output_bias,
    };
    admit(&graph_payload(shape, loss_identity))
}

#[derive(Clone, Copy)]
struct GraphShape {
    input_width: i32,
    model_width: i32,
    intermediate_width: i32,
    block_count: i32,
    output_width: i32,
    output_bias: bool,
}

fn graph_payload(shape: GraphShape, loss_identity: LossIdentity) -> Vec<u8> {
    let source = String::from_utf8_lossy(GRAPH_ONLY);
    source
        .replacen("\"batch_size\":4", "\"batch_size\":1", 1)
        .replacen(
            "\"block_count\":2",
            &format!("\"block_count\":{}", shape.block_count),
            1,
        )
        .replacen(
            "\"input_width\":64",
            &format!("\"input_width\":{}", shape.input_width),
            1,
        )
        .replacen(
            "\"intermediate_width\":170",
            &format!("\"intermediate_width\":{}", shape.intermediate_width),
            1,
        )
        .replacen(
            "\"model_width\":64",
            &format!("\"model_width\":{}", shape.model_width),
            1,
        )
        .replacen(
            "\"output_bias\":true",
            &format!("\"output_bias\":{}", shape.output_bias),
            1,
        )
        .replacen(
            "\"output_width\":64",
            &format!("\"output_width\":{}", shape.output_width),
            1,
        )
        .replacen(
            "\"loss_identity\":\"mean_squared_error\"",
            match loss_identity {
                LossIdentity::MeanSquaredError => "\"loss_identity\":\"mean_squared_error\"",
                LossIdentity::SoftmaxCrossEntropy => "\"loss_identity\":\"softmax_cross_entropy\"",
            },
            1,
        )
        .into_bytes()
}

fn admit(payload: &[u8]) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let digest = configuration_sha256(payload);
    Ok(validate_configuration(parse_configuration(
        payload,
        payload.len() as u64,
        &digest,
    )?)?)
}

pub(super) fn constant_engine(
    configuration: &AdmittedConfiguration,
    matrix_value: f32,
    output_bias_value: f32,
) -> Result<InitializedCubeClEngine, Box<dyn Error>> {
    build_engine(
        configuration,
        output_bias_value,
        |_| Some(matrix_value),
        None,
    )
}

pub(super) fn constant_engine_with_delta(
    configuration: &AdmittedConfiguration,
    matrix_value: f32,
    output_bias_value: f32,
    canonical_name: &str,
    element_index: usize,
    delta: f32,
) -> Result<InitializedCubeClEngine, Box<dyn Error>> {
    build_engine(
        configuration,
        output_bias_value,
        |_| Some(matrix_value),
        Some((canonical_name, element_index, delta)),
    )
}

pub(super) fn fixed_engine(
    configuration: &AdmittedConfiguration,
    output_bias_value: f32,
    down_projection_value: Option<f32>,
) -> Result<InitializedCubeClEngine, Box<dyn Error>> {
    build_engine(
        configuration,
        output_bias_value,
        |descriptor| {
            if descriptor.graph_role() == GraphParameterRole::BlockDownProjectionWeight {
                down_projection_value
            } else {
                None
            }
        },
        None,
    )
}

fn build_engine(
    configuration: &AdmittedConfiguration,
    output_bias_value: f32,
    selected_matrix_value: impl Fn(&kamerton_configuration::ParameterShapeDescriptor) -> Option<f32>,
    parameter_delta: Option<(&str, usize, f32)>,
) -> Result<InitializedCubeClEngine, Box<dyn Error>> {
    let model = *configuration.model_configuration();
    let plan = ParameterShapePlan::new(&model);
    let capacity = usize::try_from(plan.parameter_count())?;
    let mut host_parameters = Vec::new();
    host_parameters.try_reserve_exact(capacity)?;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        let value = match descriptor.kind() {
            ParameterKind::MatrixWeight => selected_matrix_value(&descriptor)
                .unwrap_or((plan.matrix_ordinal(&descriptor)? + 1) as f32),
            ParameterKind::NormalizationScale => 1.0,
            ParameterKind::Bias => output_bias_value,
        };
        let value_count = usize::try_from(descriptor.shape().element_count())?;
        let mut values = vec![value; value_count];
        if let Some((canonical_name, element_index, delta)) = parameter_delta
            && descriptor.canonical_name() == canonical_name
        {
            let selected = values
                .get_mut(element_index)
                .ok_or("test parameter element is out of range")?;
            *selected += delta;
        }
        host_parameters.push(HostParameter::new(descriptor, values)?);
    }
    let client: Client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let parameter_registry = CubeClParameterRegistry::upload(&client, host_parameters)?;
    client.flush().map_err(|error| error.to_string())?;
    let graph_storage = super::graph_storage::GraphStorageDataType::for_graph(
        configuration.execution_configuration(),
    );
    Ok(InitializedCubeClEngine {
        client,
        completion: super::completion::CubeClCompletionSlot::default(),
        parameter_registry,
        model_configuration: model,
        graph_storage,
        activation_cache: None,
        forward_state: None,
    })
}
