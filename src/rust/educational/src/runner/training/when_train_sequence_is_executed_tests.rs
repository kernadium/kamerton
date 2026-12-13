//! Multi-step private composition matches the existing direct native update route exactly.

use super::super::forward::forward_tensors::ForwardTarget;
use super::super::optimizer::native_optimizer_test_support::{binary32, gradients, snapshot};
use super::super::snapshot::snapshot_json::{array, content, field, string};
use super::train_sequence::PreparedStep;
use super::training_state::TrainingState;
use super::when_train_step_is_composed_tests::training_pair;
use kamerton_contracts::v1::{ArtifactReference, ElementDataType, ProtocolJsonValue};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::request_roles::train_sequence::StepIdentity;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32_adamw(false, false, false)]
#[case::bf16_adamw(true, false, false)]
#[case::fp32_hybrid_frozen(false, true, true)]
#[case::bf16_hybrid(true, true, false)]
fn should_match_direct_updates_when_train_reuses_one_private_step_for_each_source_pair(
    #[case] bf16: bool,
    #[case] hybrid: bool,
    #[case] frozen: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: independent initial owners and three distinct ordered original input/target pairs.
    let (mut reference, configuration, state, freeze) = training_pair(bf16, hybrid, frozen)?;
    let values = [(2.0_f32, 0.5_f32), (1.0, -0.25), (-1.0, 0.75)];
    let references = pair_references(&values)?;
    let prepared = prepare_pairs(&values, &references)?;
    // When: train executes the native step repeatedly, while the reference invokes prior public native owners.
    let (state, result) = execute_observed(state, &configuration, &prepared, &freeze)?;
    assert!(result.final_step.output.is_empty());
    assert!(result.final_step.backward_output.is_empty());
    assert!(result.final_step.gradient_snapshot.is_empty());
    let mut incoming = result.before.generation.clone();
    for (((input, target), prepared), row) in values.into_iter().zip(&prepared).zip(&result.steps) {
        let gradients = gradients(&mut reference, input, target)?;
        let loss = f64::from(gradients.result().loss().values()[0]);
        super::super::apply_native_optimizer(
            &mut reference.engine,
            &mut reference.optimizer,
            &reference.configuration,
            &gradients,
            &freeze,
            &reference.initialization_record,
        )?;
        assert_row(
            row,
            &incoming,
            reference.engine.parameter_generation_id(),
            loss,
            prepared,
        )?;
        incoming = reference.engine.parameter_generation_id().into();
    }
    // Then: every intermediate generation/loss and all four final-state bytes match without a new math path.
    let expected = snapshot(&reference)?;
    assert_eq!(result.final_step.parameters, expected.0.bytes());
    assert_eq!(result.final_step.optimizer, expected.1);
    assert_eq!(result.final_step.after.generation, incoming);
    assert_eq!(result.before.update_count, 0);
    assert_eq!(result.final_step.after.update_count, 3);
    assert_eq!(result.steps.len(), 3);
    if frozen {
        assert_eq!(
            result.before.fingerprint,
            result.final_step.after.fingerprint
        );
    }
    assert!(state.engine.activation_cache().is_none());
    assert_provenance(&result)?;
    Ok(())
}

fn execute_observed(
    state: TrainingState,
    configuration: &crate::configuration::AdmittedConfiguration,
    prepared: &[PreparedStep],
    freeze: &crate::optimizer::OptimizerFreezeSelection,
) -> Result<(TrainingState, super::train_sequence::TrainResult), Box<dyn Error>> {
    super::training_step::capture_observation::take();
    crate::optimizer::persistence_observation::take();
    crate::engine::persistence_observation::take();
    let (state, result) = super::train_sequence::execute(state, configuration, prepared, freeze)?;
    assert_eq!(super::training_step::capture_observation::take(), 1);
    // Observe actual persistence boundaries, including independent reread: only final publication
    // may encode each complete state. Hidden native-step dumps/loads are not exempt.
    assert_eq!(crate::optimizer::persistence_observation::take(), (1, 1));
    assert_eq!(crate::engine::persistence_observation::take(), (1, 0));
    Ok((state, result))
}

fn pair_references(
    values: &[(f32, f32)],
) -> Result<Vec<(ArtifactReference, ArtifactReference)>, Box<dyn Error>> {
    values
        .iter()
        .enumerate()
        .map(|(ordinal, (input, target))| {
            Ok((
                artifact(ordinal, "input", *input)?,
                artifact(ordinal, "target", *target)?,
            ))
        })
        .collect()
}

fn prepare_pairs(
    values: &[(f32, f32)],
    references: &[(ArtifactReference, ArtifactReference)],
) -> Result<Vec<PreparedStep>, Box<dyn Error>> {
    values
        .iter()
        .zip(references)
        .enumerate()
        .map(|(ordinal, ((input, target), (input_ref, target_ref)))| {
            Ok(PreparedStep {
                identity: StepIdentity::new(format!("{ordinal:08}"), input_ref, target_ref),
                input: binary32(*input)?,
                target: ForwardTarget::MeanSquaredError(binary32(*target)?),
            })
        })
        .collect()
}

fn assert_row(
    row: &ProtocolJsonValue,
    incoming: &str,
    outgoing: &str,
    loss: f64,
    pair: &PreparedStep,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(row.object_members().ok_or("row")?.len(), 6);
    assert_eq!(
        field(row, "incoming_parameter_generation_id")?,
        string(incoming)
    );
    assert_eq!(
        field(row, "outgoing_parameter_generation_id")?,
        string(outgoing)
    );
    assert_ne!(incoming, outgoing);
    let ProtocolJsonValue::Number(actual_loss) = field(row, "loss")? else {
        return Err("loss".into());
    };
    assert_eq!(actual_loss.parse::<f64>()?, loss);
    assert_eq!(field(row, "step_ordinal")?, string(&pair.identity.ordinal));
    assert_eq!(
        field(row, "input_artifact_identity")?,
        content(&pair.identity.input)
    );
    assert_eq!(
        field(row, "target_artifact_identity")?,
        content(&pair.identity.target)
    );
    Ok(())
}

fn assert_provenance(result: &super::train_sequence::TrainResult) -> Result<(), Box<dyn Error>> {
    let request = super::super::protocol::dispatch_test_support::valid_request(
        "train",
        crate::kernels::EducationalExecutionProfile::Binary32Diagnostic,
    );
    let outputs = super::training_application::output_references(&request, &result.final_step)?;
    let report = super::train_evidence::provenance(&request, result, &outputs)?;
    assert_eq!(report.object_members().ok_or("provenance")?.len(), 5);
    assert_eq!(field(&report, "snapshots")?, array([]));
    assert_eq!(field(&report, "train_steps")?, array(result.steps.clone()));
    assert_eq!(
        field(&report, "source_state_configuration_sha256")?,
        string(&result.source_configuration_sha256)
    );
    let update = field(&report, "update_evidence")?;
    let before = field(&update, "before")?;
    let after = field(&update, "after")?;
    assert_eq!(
        field(&before, "parameter_generation_id")?,
        string(&result.before.generation)
    );
    assert_eq!(
        field(&after, "parameter_generation_id")?,
        string(&result.final_step.after.generation)
    );
    assert_eq!(field(&before, "update_count")?, string(0));
    assert_eq!(field(&after, "update_count")?, string(3));
    assert_eq!(outputs.len(), 4);
    Ok(())
}

fn cyclic_session_work(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    step_count: usize,
    pair_count: usize,
) -> Result<kamerton_host_runner::request_roles::train_sequence::TrainWork, Box<dyn Error>> {
    use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues};
    let control =
        format!(r#"{{"schema":"kamerton.train-sequence-control/v1","step_count":{step_count}}}"#)
            .into_bytes();
    let control_ref = ArtifactReference::new(
        "train_sequence_control".into(),
        ENGINE_PROTOCOL_CONTRACT_ID.into(),
        "application/json".into(),
        "train_sequence_control.json".into(),
        control.len().to_string().into(),
        sha256_hex(&control).into(),
    );
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "cyclic-unit".into(),
        verb: "train".into(),
        output_directory: "outputs".into(),
        requested_execution: configuration
            .execution_configuration()
            .to_protocol_execution(),
        allow_substitution: false,
        configuration: ProtocolJsonValue::Object(Box::new([])),
        inputs: vec![control_ref].into_boxed_slice(),
        expected_outputs: Box::new([]),
    });
    let inputs = kamerton_runner_support::authenticate_memory_inputs(
        &request,
        &[("train_sequence_control", control.as_slice())],
        &["train_sequence_control"],
    )
    .map_err(|error| format!("{error:?}"))?;
    Ok(
        kamerton_host_runner::request_roles::train_sequence::TrainWork::for_session(
            &request, &inputs, pair_count,
        )
        .map_err(|error| error.message)?,
    )
}

#[test]
fn should_emit_single_final_step_record_with_one_state_capture_when_cyclic_progress_wraps()
-> Result<(), Box<dyn Error>> {
    // Given: independent initial owners and K=3 distinct pairs wrapped across five updates.
    let (mut reference, configuration, state, freeze) = training_pair(false, false, false)?;
    let values = [(2.0_f32, 0.5_f32), (1.0, -0.25), (-1.0, 0.75)];
    let references = pair_references(&values)?;
    let prepared = prepare_pairs(&values, &references)?;
    // When: cyclic progress executes five wrapped steps and finalizes once on non-zero pair 1.
    super::training_step::capture_observation::take();
    crate::optimizer::persistence_observation::take();
    crate::engine::persistence_observation::take();
    let mut progress = super::train_sequence::TrainProgress::for_work(
        &state,
        state.source_configuration()?.to_owned(),
        cyclic_session_work(&configuration, 5, prepared.len())?,
        prepared.len(),
    );
    let mut incoming_final = String::new();
    let mut expected_loss = 0.0_f64;
    for step_number in 0..5 {
        let pair_index = step_number % prepared.len();
        let (input, target) = values[pair_index];
        incoming_final = reference.engine.parameter_generation_id().to_owned();
        let grads = gradients(&mut reference, input, target)?;
        expected_loss = f64::from(grads.result().loss().values()[0]);
        super::super::apply_native_optimizer(
            &mut reference.engine,
            &mut reference.optimizer,
            &reference.configuration,
            &grads,
            &freeze,
            &reference.initialization_record,
        )?;
    }
    let mut owner = Some(state);
    progress.run_prefix(&mut owner, 2, &configuration, &prepared, &freeze)?;
    progress.run_prefix(&mut owner, 3, &configuration, &prepared, &freeze)?;
    let (_state, result) = progress.finish(&mut owner, &configuration, &prepared)?;
    // Then: only final capture encodes state, update_count is 5, and train_steps has 1 final record.
    assert_eq!(super::training_step::capture_observation::take(), 1);
    assert_eq!(crate::optimizer::persistence_observation::take(), (1, 1));
    assert_eq!(crate::engine::persistence_observation::take(), (1, 0));
    let expected = snapshot(&reference)?;
    assert_eq!(result.final_step.parameters, expected.0.bytes());
    assert_eq!(result.final_step.optimizer, expected.1);
    assert_eq!(result.final_step.after.update_count, 5);
    assert_eq!(result.steps.len(), 1);
    assert_row(
        &result.steps[0],
        &incoming_final,
        reference.engine.parameter_generation_id(),
        expected_loss,
        &prepared[1],
    )?;
    Ok(())
}

fn artifact(ordinal: usize, role: &str, value: f32) -> Result<ArtifactReference, Box<dyn Error>> {
    let bytes = encode_tensorpack(vec![TensorRecord::new(
        TensorName::parse(role)?,
        ElementDataType::Binary32,
        vec![1, 1],
        value.to_le_bytes().to_vec(),
    )?])?;
    Ok(ArtifactReference::new(
        format!("step_{ordinal:08}_{role}").into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        format!("step_{ordinal:08}_{role}.bin").into(),
        bytes.len().to_string().into(),
        sha256_hex(&bytes).into(),
    ))
}
