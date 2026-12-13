//! Graph-only backward shares native math and preserves original source snapshot identities.

use super::super::optimizer::native_optimizer_test_support::{binary32, fixture};
use super::super::snapshot::snapshot_json::{array, content, field, string};
use crate::configuration::{
    AdmittedConfiguration, ConfigurationRecord, OptimizerVariant, serialize_configuration,
};
use crate::{engine, kernels::EducationalExecutionProfile};
use kamerton_contracts::v1::{
    ArtifactReference, ElementDataType, EngineRequest, ProtocolJsonValue,
};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32_graph_only(false, false)]
#[case::bf16_graph_only(true, false)]
#[case::fp32_optimizer_configured(false, true)]
#[case::bf16_optimizer_configured(true, true)]
fn should_preserve_graph_only_authority_when_native_backward_and_snapshot_share_original_sources(
    #[case] bf16: bool,
    #[case] optimizer: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: bare authenticated parameters plus original FP32 values that are not BF16-exact.
    let source = fixture(OptimizerVariant::AdamW32, bf16)?;
    let configuration = configuration(&source.configuration, optimizer)?;
    let parameters = engine::dump_state(&source.engine, configuration.model_configuration())?;
    let bytes = parameters.bytes();
    let mut owner = engine::capture_parameters(
        configuration.model_configuration(),
        bytes,
        bytes.len() as u64,
        &sha256_hex(bytes),
    )?;
    let mut reference = engine::capture_parameters(
        configuration.model_configuration(),
        bytes,
        bytes.len() as u64,
        &sha256_hex(bytes),
    )?;
    let input = binary32(2.0039)?;
    let target = binary32(0.5012)?;
    let graph_target = engine::GraphTarget::MeanSquaredError(target.view()?);
    // When: the runner phase and the direct native graph execute one forward/backward without updating parameters.
    let observed = super::super::evaluate_optimizer_gradients(
        &mut owner,
        &configuration,
        &input.view()?,
        &graph_target,
    )?;
    let profile = if bf16 {
        EducationalExecutionProfile::BFloat16Conformance
    } else {
        EducationalExecutionProfile::Binary32Diagnostic
    };
    let forward = engine::forward(
        &mut reference,
        *configuration.workload_configuration().ok_or("workload")?,
        &input.view()?,
        "original-input",
        profile,
    )?;
    let direct = engine::backward(&mut reference, &forward, &graph_target, "original-input")?;
    // Then: both complete TensorPacks agree, the cache is consumed, and graph authority remains fingerprint-only.
    let gradient = super::backward_artifacts::gradient_snapshot(observed.result())?;
    assert_eq!(
        gradient,
        super::backward_artifacts::gradient_snapshot(&direct)?
    );
    assert_eq!(
        super::backward_artifacts::backward_output(observed.result())?,
        super::backward_artifacts::backward_output(&direct)?
    );
    assert_eq!(
        engine::dump_state(&owner, configuration.model_configuration())?,
        parameters
    );
    assert_eq!(
        owner.parameter_generation_id(),
        owner.parameter_registry().parameter_fingerprint_sha256()
    );
    assert_eq!(
        observed
            .result()
            .gradient_registry()
            .source_parameter_generation_id(),
        owner.parameter_generation_id()
    );
    assert!(owner.activation_cache().is_none());
    assert_snapshot(&configuration, &owner, &gradient)?;
    Ok(())
}

fn configuration(
    source: &AdmittedConfiguration,
    optimizer: bool,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let record = ConfigurationRecord::new(
        *source.model_configuration(),
        if optimizer {
            source.optimizer_configuration().copied()
        } else {
            None
        },
        source.execution_configuration().clone(),
        source.workload_configuration().copied(),
    );
    let bytes = serialize_configuration(&record)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

fn assert_snapshot(
    configuration: &AdmittedConfiguration,
    owner: &engine::InitializedEngine,
    gradient: &[u8],
) -> Result<(), Box<dyn Error>> {
    let mut values = super::super::protocol::dispatch_test_support::valid_request_values(
        "backward",
        EducationalExecutionProfile::Binary32Diagnostic,
    );
    values.configuration = super::super::json_parser::parse_json(&configuration.serialize()?)?;
    values.requested_execution = super::super::request_schema::parse_execution(field(
        &values.configuration,
        "execution_configuration",
    )?)?;
    let input = source_artifact("input", 2.0039)?;
    let target = source_artifact("target", 0.5012)?;
    let parameters = artifact(
        "parameters",
        engine::dump_state(owner, configuration.model_configuration())?.bytes(),
    );
    values.inputs = vec![parameters, input.clone(), target.clone()].into();
    let request = EngineRequest::new(values);
    let artifact = artifact("gradient_snapshot", gradient);
    let snapshot = super::super::snapshot::gradient_snapshot::project(
        &request,
        configuration,
        super::super::snapshot::gradient_snapshot::GradientSnapshotBinding {
            generation: owner.parameter_generation_id(),
            fingerprint: owner.parameter_registry().parameter_fingerprint_sha256(),
            payload: gradient,
            artifact: &artifact,
        },
        ProtocolJsonValue::Null,
    )?;
    assert_eq!(snapshot.object_members().ok_or("snapshot")?.len(), 15);
    assert_eq!(
        field(&snapshot, "parameter_generation_id")?,
        string(owner.parameter_generation_id())
    );
    assert_eq!(
        field(&snapshot, "parameter_fingerprint_sha256")?,
        string(owner.parameter_generation_id())
    );
    assert_eq!(
        field(&snapshot, "input_artifact_identities")?,
        array([content(&input)])
    );
    assert_eq!(
        field(&snapshot, "target_artifact_identity")?,
        content(&target)
    );
    let identity = field(&snapshot, "snapshot_identity")?;
    assert_eq!(field(&identity, "producer_verb")?, string("backward"));
    assert_eq!(field(&identity, "phase")?, string("backward"));
    assert_eq!(field(&identity, "type")?, string("gradient_snapshot_v1"));
    assert_eq!(
        field(&snapshot, "optimizer_state_identity")?,
        ProtocolJsonValue::Null
    );
    assert_eq!(field(&snapshot, "prng_identity")?, ProtocolJsonValue::Null);
    Ok(())
}

fn source_artifact(name: &str, value: f32) -> Result<ArtifactReference, Box<dyn Error>> {
    let bytes = kamerton_tensorpack::encode_tensorpack(vec![
        super::super::forward::forward_tensors::tensor_record(
            name,
            ElementDataType::Binary32,
            vec![1, 1],
            value.to_le_bytes().to_vec(),
        )?,
    ])?;
    Ok(artifact(name, &bytes))
}

fn artifact(name: &str, bytes: &[u8]) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        format!("{name}.tensorpack").into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}
