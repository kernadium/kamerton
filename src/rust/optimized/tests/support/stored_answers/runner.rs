//! Native `rust_optimized` graph and optimizer execution feeding the ONE canonical judge.

use kamerton_configuration::{
    AdmittedConfiguration, InitializationRecord, LossIdentity, NumericDataType, ParameterShapePlan,
};
use kamerton_contracts::v1::{ArtifactReference, ElementDataType};
use kamerton_host_optimizer::OptimizerStateArtifactPayloads;
use kamerton_host_parameters::{ParameterGenerationId, capture_parameter_state};
use kamerton_host_runner::training_freeze;
use kamerton_optimized::engine::{GradientAuthority, Parameters, Target, offered_executions};
use kamerton_optimized::runner::compose_engine;

use crate::stored_answer_suite::{
    ForwardNameConvention, GoldenCaseManifest, JudgmentEnforcement, SliceReport, TargetedRole,
    decode_tensorpack_bytes, encode_backward_tensorpack, evaluate_graph_payloads,
    evaluate_optimizer_payloads, project_forward_tensorpack,
};

/// Native `rust_optimized` forward and backward TensorPacks for one graph phase.
pub(crate) struct GraphCapture {
    pub(crate) forward: Vec<u8>,
    pub(crate) backward: Vec<u8>,
}

/// Native `rust_optimized` four-member optimizer output bundle.
pub(crate) struct OptimizerCapture {
    pub(crate) members: [Vec<u8>; 4],
}

/// Restored engine, optimizer state, and initialization record for one optimizer phase.
struct RestoredOptimizerState {
    engine: kamerton_optimized::engine::Engine,
    state: kamerton_host_optimizer::OptimizerStateAndLedger,
    initialization: InitializationRecord,
}

/// Evaluates all graph phases of one BF16 golden scenario via `rust_optimized` and the ONE judge.
pub(crate) fn run_graph_scenario(
    case: &GoldenCaseManifest,
    phases: &[&str],
) -> Result<SliceReport, String> {
    let mut outcomes = Vec::new();
    for &phase_id in phases {
        let capture = capture_graph_phase(case, phase_id)?;
        let report = evaluate_graph_payloads(
            case,
            phase_id,
            &capture.forward,
            &capture.backward,
            JudgmentEnforcement::EnforcePassing,
        )?;
        outcomes.extend(report.outcomes);
    }
    Ok(SliceReport {
        roster_id: case.roster_id.clone(),
        outcomes,
        exact_failures: Vec::new(),
    })
}

/// Evaluates all optimizer phases of one BF16 golden scenario via `rust_optimized` and the judge.
pub(crate) fn run_optimizer_scenario(
    case: &GoldenCaseManifest,
    applies: &[u64],
) -> Result<SliceReport, String> {
    let mut outcomes = Vec::new();
    let mut exact_failures = Vec::new();
    for &apply_number in applies {
        let capture = capture_optimizer_phase(case, apply_number)?;
        let report = evaluate_optimizer_payloads(
            case,
            apply_number,
            &capture.members,
            JudgmentEnforcement::EnforcePassing,
        )?;
        outcomes.extend(report.outcomes);
        exact_failures.extend(report.exact_failures);
    }
    Ok(SliceReport {
        roster_id: case.roster_id.clone(),
        outcomes,
        exact_failures,
    })
}

/// Captures and canonically judges a passing graph baseline, confirming targeted roles pass.
pub(crate) fn capture_passing_graph_baseline(
    case: &GoldenCaseManifest,
    phase_id: &str,
    expected_passing_roles: &[&str],
) -> Result<(GraphCapture, SliceReport), String> {
    let capture = capture_graph_phase(case, phase_id)?;
    let report = evaluate_graph_payloads(
        case,
        phase_id,
        &capture.forward,
        &capture.backward,
        JudgmentEnforcement::EnforcePassing,
    )?;
    for &role in expected_passing_roles {
        if !report.role_passed("graph", role) {
            return Err(format!(
                "baseline optimized graph role {phase_id}/{role} did not pass"
            ));
        }
    }
    Ok((capture, report))
}

/// Captures and canonically judges a passing optimizer baseline, confirming targeted roles pass.
pub(crate) fn capture_passing_optimizer_baseline(
    case: &GoldenCaseManifest,
    apply_number: u64,
    expected_passing_targets: &[TargetedRole],
) -> Result<(OptimizerCapture, SliceReport), String> {
    let capture = capture_optimizer_phase(case, apply_number)?;
    let report = evaluate_optimizer_payloads(
        case,
        apply_number,
        &capture.members,
        JudgmentEnforcement::EnforcePassing,
    )?;
    for target in expected_passing_targets {
        if !report.role_passed(target.family, target.role) {
            return Err(format!(
                "baseline optimized optimizer role {}/{} did not pass",
                target.family, target.role
            ));
        }
    }
    Ok((capture, report))
}

/// Executes one graph phase with 1 worker and 4 workers, asserting bit-identical outputs.
pub(crate) fn capture_graph_phase(
    case: &GoldenCaseManifest,
    phase_id: &str,
) -> Result<GraphCapture, String> {
    let serial = execute_graph_once(case, phase_id, 1)?;
    let parallel = execute_graph_once(case, phase_id, 4)?;
    if serial.forward != parallel.forward || serial.backward != parallel.backward {
        return Err(format!(
            "rust_optimized graph {}/{phase_id} diverged across worker counts",
            case.roster_id
        ));
    }
    Ok(serial)
}

/// Executes one optimizer phase with 1 worker and 4 workers, asserting bit-identical outputs.
pub(crate) fn capture_optimizer_phase(
    case: &GoldenCaseManifest,
    apply_number: u64,
) -> Result<OptimizerCapture, String> {
    let serial = execute_optimizer_once(case, apply_number, 1)?;
    let parallel = execute_optimizer_once(case, apply_number, 4)?;
    if serial.members != parallel.members {
        return Err(format!(
            "rust_optimized optimizer {}/apply{apply_number:02} diverged across worker counts",
            case.roster_id
        ));
    }
    Ok(serial)
}

fn load_bf16_configuration(case: &GoldenCaseManifest) -> Result<AdmittedConfiguration, String> {
    case.admit_bf16_configuration(|_| {
        offered_executions()
            .map_err(|error| error.to_string())?
            .into_iter()
            .find(|candidate| candidate.compute_data_type() == NumericDataType::Bfloat16)
            .ok_or_else(|| "BF16 rust_optimized execution route absent".to_owned())
    })
}

fn execute_graph_once(
    case: &GoldenCaseManifest,
    phase_id: &str,
    workers: usize,
) -> Result<GraphCapture, String> {
    let configuration = load_bf16_configuration(case)?;
    let model = *configuration.model_configuration();
    let workload = *configuration
        .workload_configuration()
        .ok_or("workload absent in golden configuration")?;
    let loss_kind = workload.loss_identity().ok_or("loss identity absent")?;
    let parameter_role = if phase_id == "phase01" {
        "initial_parameters".to_owned()
    } else {
        format!("{phase_id}_starting_parameters")
    };
    let parameter_payload = case.load_artifact(&parameter_role)?;
    let parameters = Parameters::capture(
        model,
        &parameter_payload.bytes,
        parameter_payload.bytes.len() as u64,
        &parameter_payload.digest_sha256,
    )
    .map_err(|error| error.to_string())?;
    let mut engine =
        compose_engine(parameters, configuration, workers).map_err(|error| error.to_string())?;
    let (_, input_values) = case.load_single_tensor_words(
        "logical_input",
        ElementDataType::Binary32,
        f32::from_le_bytes,
    )?;
    let batch = workload.batch_size() as usize;
    let batch_identity = format!("optimized-stored:{}:{phase_id}", case.roster_id);
    engine
        .forward(input_values, batch, &batch_identity)
        .map_err(|error| error.to_string())?;
    let cache_bytes = engine.dump_cache().map_err(|error| error.to_string())?;
    let output_role = match loss_kind {
        LossIdentity::MeanSquaredError => "prediction",
        LossIdentity::SoftmaxCrossEntropy => "logits",
    };
    let cache_records = decode_tensorpack_bytes(&cache_bytes)?;
    let forward = project_forward_tensorpack(
        case,
        phase_id,
        &cache_records,
        &ForwardNameConvention {
            output_role,
            output_source: "output",
            final_normalization_source: "final.normalized",
            normalized_suffix: ".normalized",
            residual_suffix: ".residual",
        },
    )?;
    let backward = capture_graph_backward(case, &mut engine, loss_kind, &batch_identity)?;
    Ok(GraphCapture { forward, backward })
}

fn capture_graph_backward(
    case: &GoldenCaseManifest,
    engine: &mut kamerton_optimized::engine::Engine,
    loss_kind: LossIdentity,
    batch_identity: &str,
) -> Result<Vec<u8>, String> {
    let backward_result = match loss_kind {
        LossIdentity::MeanSquaredError => {
            let (_, values) = case.load_single_tensor_words(
                "logical_target",
                ElementDataType::Binary32,
                f32::from_le_bytes,
            )?;
            engine.backward(Target::MeanSquaredError(&values), batch_identity)
        }
        LossIdentity::SoftmaxCrossEntropy => {
            let (_, labels) = case.load_single_tensor_words(
                "logical_target",
                ElementDataType::Unsigned32,
                u32::from_le_bytes,
            )?;
            engine.backward(Target::SoftmaxCrossEntropy(&labels), batch_identity)
        }
    }
    .map_err(|error| error.to_string())?;
    if engine.forward_state().is_some() {
        return Err("rust_optimized backward left forward_state occupied".into());
    }
    let input_gradient = backward_result
        .input_gradient()
        .record("input_gradient")
        .map_err(|error| error.to_string())?;
    let gradient_bytes = backward_result
        .gradients()
        .dump()
        .map_err(|error| error.to_string())?;
    encode_backward_tensorpack(
        input_gradient,
        backward_result.loss(),
        decode_tensorpack_bytes(&gradient_bytes)?,
        Ok,
    )
}

fn make_tensorpack_reference(role: &str, bytes: &[u8], sha256: &str) -> ArtifactReference {
    ArtifactReference::new(
        role.into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        format!("{role}.tpk").into(),
        bytes.len().to_string().into(),
        sha256.into(),
    )
}

fn restore_starting_optimizer(
    case: &GoldenCaseManifest,
    phase: &str,
    workers: usize,
) -> Result<RestoredOptimizerState, String> {
    let configuration = load_bf16_configuration(case)?;
    let model = *configuration.model_configuration();
    let starting = case.load_optimizer_starting_artifacts(phase, &model)?;
    let generation_id = ParameterGenerationId::parse(&starting.parameter_generation_id)
        .map_err(|error| error.to_string())?;
    let registry = capture_parameter_state(
        &model,
        &starting.parameters.bytes,
        starting.parameters.bytes.len() as u64,
        &starting.parameters.digest_sha256,
    )
    .map_err(|error| error.to_string())?
    .with_generation(generation_id);
    let parameters =
        Parameters::from_registry(model, registry).map_err(|error| error.to_string())?;
    let engine =
        compose_engine(parameters, configuration, workers).map_err(|error| error.to_string())?;
    let payloads = OptimizerStateArtifactPayloads::capture(
        &starting.descriptor.bytes,
        &starting.state_tensorpack.bytes,
        &starting.ledger.bytes,
    )
    .map_err(|error| error.to_string())?;
    let state = engine
        .restore_optimizer(
            &payloads,
            starting.descriptor.bytes.len() as u64,
            &starting.descriptor.digest_sha256,
            &starting.initialization,
        )
        .map_err(|error| error.to_string())?;
    Ok(RestoredOptimizerState {
        engine,
        state,
        initialization: starting.initialization,
    })
}

fn execute_optimizer_once(
    case: &GoldenCaseManifest,
    apply_number: u64,
    workers: usize,
) -> Result<OptimizerCapture, String> {
    let phase = format!("apply{apply_number:02}");
    let mut restored = restore_starting_optimizer(case, &phase, workers)?;
    let model = restored.engine.model();
    let input_payload = case.load_artifact("logical_input")?;
    let target_payload = case.load_artifact("logical_target")?;
    let gradient_payload = case.load_artifact(&format!("{phase}_expected_gradient_snapshot"))?;
    let freeze_payload = case.load_artifact(&format!("{phase}_freeze_selection"))?;
    let input_reference =
        make_tensorpack_reference("input", &input_payload.bytes, &input_payload.digest_sha256);
    let target_reference = make_tensorpack_reference(
        "target",
        &target_payload.bytes,
        &target_payload.digest_sha256,
    );
    let gradient_reference = make_tensorpack_reference(
        "gradient_snapshot",
        &gradient_payload.bytes,
        &gradient_payload.digest_sha256,
    );
    let gradients = restored
        .engine
        .capture_gradients(
            &gradient_payload.bytes,
            GradientAuthority {
                configuration_sha256: restored.engine.configuration().configuration_sha256(),
                generation: restored.engine.parameters().registry().generation_id(),
                fingerprint: restored
                    .engine
                    .parameters()
                    .registry()
                    .parameter_fingerprint_sha256(),
                payload: &gradient_reference,
                input: &input_reference,
                target: &target_reference,
                batch_identity: &input_payload.digest_sha256,
            },
        )
        .map_err(|error| error.to_string())?;
    let freeze = training_freeze::admit(&freeze_payload.bytes, &ParameterShapePlan::new(&model))
        .map_err(|error| error.to_string())?;
    restored
        .engine
        .apply_optimizer(
            &mut restored.state,
            &gradients,
            &freeze,
            &restored.initialization,
        )
        .map_err(|error| error.to_string())?;
    let next_parameters = restored
        .engine
        .parameters()
        .dump()
        .map_err(|error| error.to_string())?
        .into_parts()
        .0;
    let (next_descriptor, next_state, next_ledger) = restored
        .engine
        .dump_optimizer(&restored.state, &restored.initialization)
        .map_err(|error| error.to_string())?
        .into_parts();
    Ok(OptimizerCapture {
        members: [next_parameters, next_descriptor, next_state, next_ledger],
    })
}
