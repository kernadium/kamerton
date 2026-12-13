//! Exact shared-native composition and mandatory snapshot projection laws.

use super::super::optimizer::native_optimizer_test_support::{
    binary32, fixture, freeze, gradients, snapshot,
};
use super::super::optimizer::optimizer_parameter_source::RegistryParameterSource;
use super::super::snapshot::snapshot_json::{array, content, digest, field, string};
use super::training_state::TrainingState;
use crate::configuration::{OptimizerVariant, ParameterShapePlan};
use crate::{engine, optimizer};
use kamerton_contracts::v1::{
    ArtifactReference, ElementDataType, EngineRequest, ProtocolJsonValue,
    canonicalize_protocol_json,
};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32_adamw(false, false, false)]
#[case::bf16_adamw(true, false, false)]
#[case::fp32_hybrid(false, true, false)]
#[case::bf16_hybrid_frozen(true, true, true)]
fn should_match_native_owners_exactly_when_train_step_composes_existing_operations(
    #[case] bf16: bool,
    #[case] hybrid: bool,
    #[case] frozen: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: two independently admitted native owners restored from identical ordinary initial state.
    let (mut reference, configuration, mut state, freeze) = training_pair(bf16, hybrid, frozen)?;
    let before = engine::dump_state(&state.engine, configuration.model_configuration())?;
    let input = binary32(2.0)?;
    let target = binary32(0.5)?;
    // When: train-step and the preexisting native gradient/update composition each execute once.
    let result = super::training_step::execute(
        &mut state,
        &configuration,
        &input.view()?,
        &engine::GraphTarget::MeanSquaredError(target.view()?),
        &freeze,
    )?;
    let gradients = gradients(&mut reference, 2.0, 0.5)?;
    super::super::apply_native_optimizer(
        &mut reference.engine,
        &mut reference.optimizer,
        &reference.configuration,
        &gradients,
        &freeze,
        &reference.initialization_record,
    )?;
    let expected = snapshot(&reference)?;
    // Then: every state byte and both generation/fingerprint identities match without another numerical path.
    assert_eq!(result.parameters, expected.0.bytes());
    assert_eq!(result.optimizer, expected.1);
    assert_eq!(
        result.after.generation,
        reference.engine.parameter_generation_id()
    );
    assert_eq!(
        result.before.generation,
        before.artifact().parameter_generation_id().as_str()
    );
    assert_ne!(result.before.generation, result.after.generation);
    assert_eq!(result.before.update_count, 0);
    assert_eq!(result.after.update_count, 1);
    if frozen {
        assert_eq!(result.before.fingerprint, result.after.fingerprint);
    }
    assert!(state.engine.activation_cache().is_none());
    assert_evidence(&configuration, &result)?;
    Ok(())
}

fn assert_evidence(
    configuration: &crate::configuration::AdmittedConfiguration,
    step: &super::training_step::TrainingStep,
) -> Result<(), Box<dyn Error>> {
    let mut values = super::super::protocol::dispatch_test_support::valid_request_values(
        "train-step",
        crate::kernels::EducationalExecutionProfile::Binary32Diagnostic,
    );
    values.configuration = super::super::json_parser::parse_json(&configuration.serialize()?)?;
    let request = EngineRequest::new(values);
    let outputs = request
        .expected_outputs()
        .iter()
        .map(|role| {
            let bytes = step.member(role.name()).ok_or("output")?;
            Ok(ArtifactReference::new(
                role.name().into(),
                role.contract_id().into(),
                role.media_type().into(),
                role.path().into(),
                bytes.len().to_string().into(),
                sha256_hex(bytes).into(),
            ))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let evidence = super::training_evidence::provenance(
        &request,
        configuration,
        step,
        &outputs,
        ProtocolJsonValue::Null,
    )?;
    assert_eq!(evidence.object_members().ok_or("provenance")?.len(), 5);
    assert_snapshot(&evidence, &request, configuration, step, &outputs)?;
    assert_update(&evidence, step)
}

fn assert_snapshot(
    evidence: &ProtocolJsonValue,
    request: &EngineRequest,
    configuration: &crate::configuration::AdmittedConfiguration,
    step: &super::training_step::TrainingStep,
    outputs: &[ArtifactReference],
) -> Result<(), Box<dyn Error>> {
    let ProtocolJsonValue::Array(snapshots) = field(evidence, "snapshots")? else {
        return Err("snapshots".into());
    };
    assert_eq!(snapshots.len(), 1);
    let snapshot = &snapshots[0];
    assert_eq!(snapshot.object_members().ok_or("snapshot")?.len(), 15);
    assert_eq!(
        field(snapshot, "parameter_generation_id")?,
        string(&step.before.generation)
    );
    assert_eq!(
        field(snapshot, "parameter_fingerprint_sha256")?,
        string(&step.before.fingerprint)
    );
    assert_eq!(
        field(snapshot, "configuration_sha256")?,
        string(configuration.configuration_sha256())
    );
    let input = super::training_state::reference(request, "input")?;
    assert_eq!(
        field(snapshot, "input_artifact_identities")?,
        array([content(input)])
    );
    assert_eq!(
        field(snapshot, "target_artifact_identity")?,
        content(super::training_state::reference(request, "target")?)
    );
    let inventory = field(snapshot, "payload_inventory_identity")?;
    let rows = field(&inventory, "records")?;
    assert_eq!(field(&inventory, "records_sha256")?, string(digest(&rows)?));
    let gradient = outputs
        .iter()
        .find(|role| role.name() == "gradient_snapshot")
        .ok_or("gradient")?;
    assert_eq!(field(&inventory, "artifact")?, content(gradient));
    Ok(())
}

fn assert_update(
    evidence: &ProtocolJsonValue,
    step: &super::training_step::TrainingStep,
) -> Result<(), Box<dyn Error>> {
    let update = field(evidence, "update_evidence")?;
    let before = field(&update, "before")?;
    let after = field(&update, "after")?;
    assert_eq!(before.object_members().ok_or("before")?.len(), 6);
    assert_eq!(after.object_members().ok_or("after")?.len(), 6);
    assert_eq!(
        field(&before, "parameter_generation_id")?,
        string(&step.before.generation)
    );
    assert_eq!(
        field(&after, "parameter_generation_id")?,
        string(&step.after.generation)
    );
    assert_eq!(field(&before, "update_count")?, string(0));
    assert_eq!(field(&after, "update_count")?, string(1));
    assert_eq!(
        field(evidence, "source_state_configuration_sha256")?,
        string(&step.source_configuration_sha256)
    );
    Ok(())
}

pub(super) fn training_pair(
    bf16: bool,
    hybrid: bool,
    frozen: bool,
) -> Result<
    (
        super::super::optimizer::native_optimizer_test_support::SnapshotFixture,
        crate::configuration::AdmittedConfiguration,
        TrainingState,
        optimizer::OptimizerFreezeSelection,
    ),
    Box<dyn Error>,
> {
    let variant = if hybrid {
        OptimizerVariant::HybridBlockwiseAdamW8Bit
    } else {
        OptimizerVariant::AdamW32
    };
    let reference = loaded(variant, bf16)?;
    let source = loaded(variant, bf16)?;
    let freeze = freeze(&source, frozen)?;
    let state = TrainingState {
        engine: source.engine,
        optimizer: source.optimizer,
        initialization: source.initialization_record,
    };
    Ok((reference, source.configuration, state, freeze))
}

pub(in crate::runner) fn loaded(
    variant: OptimizerVariant,
    bf16: bool,
) -> Result<super::super::optimizer::native_optimizer_test_support::SnapshotFixture, Box<dyn Error>>
{
    let mut fixture = fixture(variant, bf16)?;
    let plan = ParameterShapePlan::new(fixture.configuration.model_configuration());
    let source = RegistryParameterSource::new(fixture.engine.parameter_registry());
    let bindings = optimizer::OptimizerStateBindings::new(&plan, &fixture.configuration, &source)?;
    fixture.optimizer = optimizer::load_state(
        &bindings,
        &fixture.state,
        fixture.state.descriptor_bytes().len() as u64,
        &sha256_hex(fixture.state.descriptor_bytes()),
        &fixture.initialization_record,
    )?;
    Ok(fixture)
}

#[test]
fn should_match_physical_inventory_known_answer_when_gradient_pack_has_two_scalars()
-> Result<(), Box<dyn Error>> {
    // Given: two FP32 scalars whose TENSORPACK-001 headers place payloads at absolute offsets 128 and 192.
    let bytes = encode_tensorpack(
        ["alpha", "omega"]
            .iter()
            .map(|name| {
                TensorRecord::new(
                    TensorName::parse(*name)?,
                    ElementDataType::Binary32,
                    Vec::new(),
                    1.0_f32.to_le_bytes().to_vec(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?,
    )?;
    // When: the authenticated codec inventory is projected into mandatory gradient snapshot metadata.
    let inventory = super::super::snapshot::snapshot_inventory::gradients(&bytes)?;
    // Then: the complete closed projection matches the independent exact offsets/types/shapes.
    assert_eq!(canonicalize_protocol_json(&inventory)?, br#"[{"dtype_code":1,"name":"alpha","payload_byte_count":"4","payload_offset_bytes":"128","shape_dimensions":[]},{"dtype_code":1,"name":"omega","payload_byte_count":"4","payload_offset_bytes":"192","shape_dimensions":[]}]"#);
    let mut malformed = bytes;
    malformed[0] ^= 1;
    assert!(super::super::snapshot::snapshot_inventory::gradients(&malformed).is_err());
    Ok(())
}

#[rstest]
#[case::missing("")]
#[case::zero("0000000000000000000000000000000000000000")]
#[case::uppercase("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")]
#[case::short("1234")]
fn should_refuse_source_context_when_one_git_identity_is_not_admissible(#[case] invalid: &str) {
    // Given: one valid syntactic commit and an adjacent missing/noncanonical tree identity.
    let commit = "a".repeat(40);
    // When: immutable orchestration context is captured without consulting ambient repository state.
    let result = super::super::snapshot::snapshot_producer::SourceContext::admit(
        commit.clone(),
        invalid.into(),
    );
    // Then: absence is preserved instead of minting a HEAD-derived or placeholder identity.
    assert!(result.is_none());
    assert!(
        super::super::snapshot::snapshot_producer::SourceContext::admit(commit.clone(), commit)
            .is_some()
    );
}

#[test]
fn should_preserve_snapshot_digest_bytes_and_failure_classification() -> Result<(), Box<dyn Error>>
{
    // Given: one canonical value and each existing closed canonicalization refusal.
    let value = super::super::snapshot::snapshot_json::object(vec![("value", string("retained"))]);
    let invalid = [
        super::super::snapshot::snapshot_json::object(vec![
            ("duplicate", string("a")),
            ("duplicate", string("b")),
        ]),
        ProtocolJsonValue::Number("NaN".into()),
        ProtocolJsonValue::Number("9007199254740992".into()),
    ];
    // When: the engine consumes the shared digest directly and converts errors at its boundary.
    assert_eq!(
        digest(&value)?,
        sha256_hex(&canonicalize_protocol_json(&value)?)
    );
    for value in invalid {
        let expected = digest(&value)
            .err()
            .ok_or("invalid snapshot value was accepted by the shared digest")?;
        let observed: Result<String, super::super::operation_error::OperationFailure> =
            (|| Ok(digest(&value)?))();
        // Then: the same refusal message remains an execution failure, not a usage or IO claim.
        let observed = observed
            .err()
            .ok_or("invalid snapshot value was accepted by the engine boundary")?;
        assert!(matches!(
            observed.class,
            super::super::operation_error::OperationFailureClass::Failed
        ));
        assert_eq!(observed.to_string(), expected.to_string());
    }
    let absent = field(&value, "absent")
        .err()
        .ok_or("missing snapshot field was accepted")?;
    assert!(matches!(
        absent.class,
        super::super::operation_error::OperationFailureClass::Failed
    ));
    assert_eq!(absent.to_string(), "snapshot projection member absent");
    Ok(())
}
