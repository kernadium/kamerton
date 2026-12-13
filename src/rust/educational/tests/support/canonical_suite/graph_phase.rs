//! Native `rust_educational` BF16 graph phase execution feeding the ONE canonical judge.

use kamerton_contracts::v1::ElementDataType;
use kamerton_educational::configuration::LossIdentity;
use kamerton_educational::data_type::{Tensor, TensorElement};
use kamerton_educational::engine::{self, GraphBackwardResult, GraphInputGradient, GraphTarget};
use kamerton_educational::kernels::EducationalExecutionProfile;
use kamerton_tensorpack::{TensorName, TensorRecord};

use super::admit_bf16_configuration;
use crate::stored_answer_suite::tensorpack::fp32_record;
use crate::stored_answer_suite::{
    ForwardNameConvention, GoldenCaseManifest, JudgmentEnforcement, SliceReport,
    decode_tensorpack_bytes, encode_backward_tensorpack as pack_backward_records,
    evaluate_graph_payloads, project_forward_tensorpack,
};

/// Bit-deterministic native graph phase TensorPack outputs ready for the canonical judge.
#[derive(Clone, Debug)]
pub(crate) struct NativeGraphPhaseOutput {
    pub(crate) forward_tensorpack: Vec<u8>,
    pub(crate) backward_tensorpack: Vec<u8>,
}

/// Evaluates all BF16 graph phases of a scenario natively and judges them via `kamerton_canonical`.
pub(crate) fn evaluate_scenario_graph(
    context: &GoldenCaseManifest,
    phases: &[&str],
) -> Result<SliceReport, String> {
    let mut outcomes = Vec::new();
    for phase_id in phases {
        let observed = execute_native_graph_phase(context, phase_id)?;
        let report = evaluate_graph_payloads(
            context,
            phase_id,
            &observed.forward_tensorpack,
            &observed.backward_tensorpack,
            JudgmentEnforcement::EnforcePassing,
        )?;
        outcomes.extend(report.outcomes);
    }
    Ok(SliceReport {
        roster_id: context.roster_id.clone(),
        outcomes,
        exact_failures: Vec::new(),
    })
}

/// Runs and canonically judges an unmutated graph baseline, confirming required roles pass.
pub(crate) fn verified_graph_baseline(
    context: &GoldenCaseManifest,
    phase_id: &str,
    required_roles: &[&str],
) -> Result<NativeGraphPhaseOutput, String> {
    let baseline = execute_native_graph_phase(context, phase_id)?;
    let report = evaluate_graph_payloads(
        context,
        phase_id,
        &baseline.forward_tensorpack,
        &baseline.backward_tensorpack,
        JudgmentEnforcement::EnforcePassing,
    )?;
    for &role in required_roles {
        if !report.role_passed("graph", role) {
            return Err(format!("baseline graph role {phase_id}/{role} failed"));
        }
    }
    Ok(baseline)
}

/// Executes one BF16 graph phase twice natively and verifies bit-identical TensorPack outputs.
pub(crate) fn execute_native_graph_phase(
    context: &GoldenCaseManifest,
    phase_id: &str,
) -> Result<NativeGraphPhaseOutput, String> {
    let first = run_native_graph_phase_once(context, phase_id)?;
    let second = run_native_graph_phase_once(context, phase_id)?;
    if first.forward_tensorpack != second.forward_tensorpack
        || first.backward_tensorpack != second.backward_tensorpack
    {
        return Err(format!(
            "rust_educational graph phase {}/{phase_id} is not bit-deterministic",
            context.roster_id
        ));
    }
    Ok(first)
}

fn load_logical_tensor<Element: TensorElement>(
    context: &GoldenCaseManifest,
    role: &str,
    expected_type: ElementDataType,
    decode_word: fn([u8; 4]) -> Element,
) -> Result<Tensor<Element>, String> {
    let (shape, values) = context.load_single_tensor_words(role, expected_type, decode_word)?;
    Tensor::new(values, shape).map_err(|error| error.to_string())
}

fn run_native_graph_phase_once(
    context: &GoldenCaseManifest,
    phase_id: &str,
) -> Result<NativeGraphPhaseOutput, String> {
    let configuration = admit_bf16_configuration(context)?;
    let parameter_role = if phase_id == "phase01" {
        "initial_parameters".to_owned()
    } else {
        format!("{phase_id}_starting_parameters")
    };
    let parameter_artifact = context.load_artifact(&parameter_role)?;
    let mut engine = engine::capture_parameters(
        configuration.model_configuration(),
        &parameter_artifact.bytes,
        parameter_artifact.bytes.len() as u64,
        &parameter_artifact.digest_sha256,
    )
    .map_err(|error| error.to_string())?;
    let input = load_logical_tensor(
        context,
        "logical_input",
        ElementDataType::Binary32,
        f32::from_le_bytes,
    )?;
    let workload = *configuration
        .workload_configuration()
        .ok_or("workload configuration absent")?;
    let loss_identity = workload.loss_identity().ok_or("loss identity absent")?;
    let batch_identity = format!("stored-answer:{}:{phase_id}", context.roster_id);
    let forward_result = engine::forward(
        &mut engine,
        workload,
        &input.view().map_err(|error| error.to_string())?,
        &batch_identity,
        EducationalExecutionProfile::BFloat16Conformance,
    )
    .map_err(|error| error.to_string())?;
    let cache_bytes = engine::dump_activation_cache(&engine, &forward_result, &configuration)
        .map_err(|error| error.to_string())?;
    let output_name = match loss_identity {
        LossIdentity::MeanSquaredError => "prediction",
        LossIdentity::SoftmaxCrossEntropy => "logits",
    };
    let cache_records = decode_tensorpack_bytes(&cache_bytes)?;
    let forward_tensorpack = project_forward_tensorpack(
        context,
        phase_id,
        &cache_records,
        &ForwardNameConvention {
            output_role: output_name,
            output_source: "output",
            final_normalization_source: "final.normalized",
            normalized_suffix: ".normalized",
            residual_suffix: ".residual",
        },
    )?;
    let backward_result = run_graph_backward(
        context,
        &mut engine,
        &forward_result,
        loss_identity,
        &batch_identity,
    )?;
    if engine.activation_cache().is_some() {
        return Err("graph backward did not consume activation cache".into());
    }
    Ok(NativeGraphPhaseOutput {
        forward_tensorpack,
        backward_tensorpack: encode_backward_tensorpack(&backward_result)?,
    })
}

fn run_graph_backward(
    context: &GoldenCaseManifest,
    engine: &mut engine::InitializedEngine,
    forward_result: &engine::GraphForwardResult,
    loss_identity: LossIdentity,
    batch_identity: &str,
) -> Result<GraphBackwardResult, String> {
    match loss_identity {
        LossIdentity::MeanSquaredError => {
            let target = load_logical_tensor(
                context,
                "logical_target",
                ElementDataType::Binary32,
                f32::from_le_bytes,
            )?;
            let target_view = target.view().map_err(|error| error.to_string())?;
            engine::backward(
                engine,
                forward_result,
                &GraphTarget::MeanSquaredError(target_view),
                batch_identity,
            )
            .map_err(|error| error.to_string())
        }
        LossIdentity::SoftmaxCrossEntropy => {
            let target = load_logical_tensor(
                context,
                "logical_target",
                ElementDataType::Unsigned32,
                u32::from_le_bytes,
            )?;
            let target_view = target.view().map_err(|error| error.to_string())?;
            engine::backward(
                engine,
                forward_result,
                &GraphTarget::SoftmaxCrossEntropy(target_view),
                batch_identity,
            )
            .map_err(|error| error.to_string())
        }
    }
}

fn encode_backward_tensorpack(backward: &GraphBackwardResult) -> Result<Vec<u8>, String> {
    let input_gradient_record = match backward.input_gradient() {
        GraphInputGradient::Binary32(tensor) => fp32_record(
            "input_gradient",
            tensor.shape().dimensions(),
            tensor.values(),
        )?,
        GraphInputGradient::BFloat16(tensor) => TensorRecord::new(
            TensorName::parse("input_gradient").map_err(|error| error.to_string())?,
            ElementDataType::BFloat16,
            tensor.shape().dimensions().to_vec(),
            tensor
                .values()
                .iter()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect(),
        )
        .map_err(|error| error.to_string())?,
    };
    pack_backward_records(
        input_gradient_record,
        backward.loss().values()[0],
        backward.gradient_registry().entries(),
        |entry| {
            fp32_record(
                entry.canonical_name(),
                entry.tensor().shape().dimensions(),
                entry.tensor().values(),
            )
        },
    )
}
