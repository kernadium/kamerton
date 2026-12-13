//! Native `rust_burn` graph and optimizer capture helpers for stored-answer comparison.

use kamerton_burn::{
    AdmittedConfiguration, BurnGraphBackwardResult, BurnGraphForwardResult, BurnGraphTarget,
    BurnOptimizerStateLoadArtifacts, BurnParameterGenerationId, BurnTrainingState,
    InitializedBurnEngine, OptimizerFreezeSelection, TensorRecord, backward, capture_parameters,
    dump_optimizer_state, dump_state, export_activation_cache, forward_with_cache_retention,
    import_gradients, load_optimizer_state,
};
use kamerton_configuration::{ExecutionConfiguration, LossIdentity};
use kamerton_contracts::v1::{ElementDataType, TensorShape, decode_freeze_ordinals};
use kamerton_dtypes::{BFloat16Bits, convert_scalar};
use kamerton_host_runner::test_support::bf16_execution_configuration;
use kamerton_tensorpack::TensorName;

use super::stored_answer_suite::tensorpack::fp32_record;
use super::stored_answer_suite::{
    ForwardNameConvention, GoldenCaseManifest, JudgmentEnforcement, SliceReport,
    encode_backward_tensorpack, evaluate_graph_payloads, evaluate_optimizer_payloads,
    project_forward_tensorpack,
};

/// Explicitly selected `rust_burn` execution route for stored-answer evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BurnRouteSelection {
    #[cfg(feature = "cpu")]
    FlexCpu,
    #[cfg(feature = "rocm")]
    RocmGpu,
}

impl BurnRouteSelection {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            #[cfg(feature = "cpu")]
            Self::FlexCpu => "burn_flex_bf16",
            #[cfg(feature = "rocm")]
            Self::RocmGpu => "burn_rocm_bf16",
        }
    }

    pub(crate) fn execution_configuration(self) -> Result<ExecutionConfiguration, String> {
        let (backend_id, configuration_id, target_id, device_id) = match self {
            #[cfg(feature = "cpu")]
            Self::FlexCpu => ("burn_flex", "rust_burn_flex_bf16", "cpu", "cpu_host"),
            #[cfg(feature = "rocm")]
            Self::RocmGpu => ("burn_rocm", "rust_burn_rocm_bf16", "hip", "hip_device_0"),
        };
        bf16_execution_configuration(
            "rust_burn",
            backend_id,
            "burn",
            configuration_id,
            target_id,
            device_id,
        )
    }
}

/// Forward and backward TensorPacks captured from `rust_burn`.
pub(crate) struct BurnGraphPayloads {
    pub(crate) forward: Vec<u8>,
    pub(crate) backward: Vec<u8>,
}

#[cfg(feature = "rocm")]
static ROCM_GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock_gpu_route(route: BurnRouteSelection) -> Option<std::sync::MutexGuard<'static, ()>> {
    match route {
        #[cfg(feature = "rocm")]
        BurnRouteSelection::RocmGpu => Some(match ROCM_GPU_LOCK.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }),
        #[cfg(feature = "cpu")]
        BurnRouteSelection::FlexCpu => None,
    }
}

/// Runs one BF16 graph phase twice on `route` and checks exact bitwise repeatability.
pub(crate) fn capture_graph_phase(
    case: &GoldenCaseManifest,
    route: BurnRouteSelection,
    phase_id: &str,
) -> Result<BurnGraphPayloads, String> {
    let _gpu_guard = lock_gpu_route(route);
    let first = execute_graph_once(case, route, phase_id)?;
    let second = execute_graph_once(case, route, phase_id)?;
    if first.forward != second.forward || first.backward != second.backward {
        return Err(format!(
            "rust_burn {} graph {}/{phase_id} was not bitwise repeatable",
            route.label(),
            case.roster_id
        ));
    }
    Ok(first)
}

/// Runs one BF16 optimizer apply twice on `route` and checks exact bitwise repeatability.
pub(crate) fn capture_optimizer_phase(
    case: &GoldenCaseManifest,
    route: BurnRouteSelection,
    apply_number: u64,
) -> Result<[Vec<u8>; 4], String> {
    let _gpu_guard = lock_gpu_route(route);
    let first = execute_optimizer_once(case, route, apply_number)?;
    let second = execute_optimizer_once(case, route, apply_number)?;
    if first != second {
        return Err(format!(
            "rust_burn {} optimizer {}/apply{apply_number:02} was not bitwise repeatable",
            route.label(),
            case.roster_id
        ));
    }
    Ok(first)
}

/// Evaluates every graph phase in `phases` for `case` through the ONE canonical judge.
pub(crate) fn run_graph_scenario(
    case: &GoldenCaseManifest,
    route: BurnRouteSelection,
    phases: &[String],
) -> Result<SliceReport, String> {
    let mut outcomes = Vec::new();
    for phase_id in phases {
        let payloads = capture_graph_phase(case, route, phase_id)?;
        let report = evaluate_graph_payloads(
            case,
            phase_id,
            &payloads.forward,
            &payloads.backward,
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

/// Evaluates every optimizer apply in `phases` for `case` through the ONE canonical judge.
pub(crate) fn run_optimizer_scenario(
    case: &GoldenCaseManifest,
    route: BurnRouteSelection,
    phases: &[String],
) -> Result<SliceReport, String> {
    let mut outcomes = Vec::new();
    let mut exact_failures = Vec::new();
    for phase_id in phases {
        let apply_number = phase_id
            .strip_prefix("apply")
            .ok_or_else(|| format!("unexpected optimizer phase {phase_id}"))?
            .parse::<u64>()
            .map_err(|error| error.to_string())?;
        let members = capture_optimizer_phase(case, route, apply_number)?;
        let report = evaluate_optimizer_payloads(
            case,
            apply_number,
            &members,
            JudgmentEnforcement::EnforcePassing,
        )?;
        exact_failures.extend(report.exact_failures);
        outcomes.extend(report.outcomes);
    }
    Ok(SliceReport {
        roster_id: case.roster_id.clone(),
        outcomes,
        exact_failures,
    })
}

fn admitted_configuration(
    case: &GoldenCaseManifest,
    route: BurnRouteSelection,
) -> Result<AdmittedConfiguration, String> {
    case.admit_bf16_configuration(|_| route.execution_configuration())
}

fn execute_graph_once(
    case: &GoldenCaseManifest,
    route: BurnRouteSelection,
    phase_id: &str,
) -> Result<BurnGraphPayloads, String> {
    let configuration = admitted_configuration(case, route)?;
    let workload = *configuration
        .workload_configuration()
        .ok_or("workload configuration absent")?;
    let loss_kind = workload.loss_identity().ok_or("loss identity absent")?;
    let parameter_role = if phase_id == "phase01" {
        "initial_parameters".to_owned()
    } else {
        format!("{phase_id}_starting_parameters")
    };
    let parameter_payload = case.load_artifact(&parameter_role)?;
    let (mut engine, _) = capture_parameters(
        &configuration,
        &parameter_payload.bytes,
        &parameter_payload.digest_sha256,
        None,
    )
    .map_err(|error| error.to_string())?;
    let (input_shape, input_values) = case.load_single_tensor_words(
        "logical_input",
        ElementDataType::Binary32,
        f32::from_le_bytes,
    )?;
    let batch_identity = format!("burn-stored:{}:{phase_id}", case.roster_id);
    let forward_result =
        forward_with_cache_retention(&mut engine, &input_shape, &input_values, &batch_identity)
            .map_err(|error| error.to_string())?;
    let output_role = match loss_kind {
        LossIdentity::MeanSquaredError => "prediction",
        LossIdentity::SoftmaxCrossEntropy => "logits",
    };
    let forward = build_forward_pack(case, phase_id, &engine, &forward_result, output_role)?;
    let reverse = execute_backward(
        &mut engine,
        &forward_result,
        case,
        loss_kind,
        &batch_identity,
    )?;
    if engine.activation_cache().is_some() {
        return Err("rust_burn backward did not consume its one-use activation cache".into());
    }
    let backward = build_backward_pack(&reverse)?;
    Ok(BurnGraphPayloads { forward, backward })
}

fn execute_backward(
    engine: &mut InitializedBurnEngine,
    forward_result: &BurnGraphForwardResult,
    case: &GoldenCaseManifest,
    loss_kind: LossIdentity,
    batch_identity: &str,
) -> Result<BurnGraphBackwardResult, String> {
    match loss_kind {
        LossIdentity::MeanSquaredError => {
            let (shape, values) = case.load_single_tensor_words(
                "logical_target",
                ElementDataType::Binary32,
                f32::from_le_bytes,
            )?;
            let target = BurnGraphTarget::MeanSquaredError {
                shape: &shape,
                values: &values,
            };
            backward(engine, forward_result, &target, batch_identity)
        }
        LossIdentity::SoftmaxCrossEntropy => {
            let (shape, class_index) = case.load_single_tensor_words(
                "logical_target",
                ElementDataType::Unsigned32,
                u32::from_le_bytes,
            )?;
            let target = BurnGraphTarget::SoftmaxCrossEntropy {
                shape: &shape,
                class_index: &class_index,
            };
            backward(engine, forward_result, &target, batch_identity)
        }
    }
    .map_err(|error| error.to_string())
}

fn build_forward_pack(
    case: &GoldenCaseManifest,
    phase_id: &str,
    engine: &InitializedBurnEngine,
    forward_result: &BurnGraphForwardResult,
    output_role: &str,
) -> Result<Vec<u8>, String> {
    let mut observed =
        export_activation_cache(engine, forward_result).map_err(|error| error.to_string())?;
    observed.push(pack_activation_record(
        output_role,
        forward_result.output_shape(),
        forward_result.output_values(),
        forward_result.activation_data_type(),
    )?);
    project_forward_tensorpack(
        case,
        phase_id,
        &observed,
        &ForwardNameConvention {
            output_role,
            output_source: output_role,
            final_normalization_source: "final_normalization.normalized",
            normalized_suffix: ".normalization.normalized",
            residual_suffix: ".next_residual_stream",
        },
    )
}

fn build_backward_pack(reverse: &BurnGraphBackwardResult) -> Result<Vec<u8>, String> {
    let input_gradient = pack_activation_record(
        "input_gradient",
        reverse.input_gradient_shape(),
        reverse.input_gradient_values(),
        reverse.activation_data_type(),
    )?;
    encode_backward_tensorpack(
        input_gradient,
        reverse.loss(),
        reverse.gradient_registry().entries(),
        |entry| {
            fp32_record(
                entry.canonical_name(),
                entry.shape().dimensions(),
                entry.values(),
            )
        },
    )
}

fn restore_training_state(
    case: &GoldenCaseManifest,
    route: BurnRouteSelection,
    prefix: &str,
) -> Result<BurnTrainingState, String> {
    let configuration = admitted_configuration(case, route)?;
    let starting =
        case.load_optimizer_starting_artifacts(prefix, configuration.model_configuration())?;
    let generation = BurnParameterGenerationId::parse(&starting.parameter_generation_id)
        .ok_or("malformed optimizer parameter generation id")?;
    let (engine, _) = capture_parameters(
        &configuration,
        &starting.parameters.bytes,
        &starting.parameters.digest_sha256,
        Some(generation),
    )
    .map_err(|error| error.to_string())?;
    let initialization_digest = case.load_artifact("initialization_record")?.digest_sha256;
    let mut state = BurnTrainingState::new(
        configuration,
        engine,
        starting.initialization,
        &initialization_digest,
    )
    .map_err(|error| error.to_string())?;
    load_optimizer_state(
        &mut state,
        BurnOptimizerStateLoadArtifacts::new(
            &starting.descriptor.bytes,
            &starting.state_tensorpack.bytes,
            &starting.ledger.bytes,
            starting.descriptor.bytes.len() as u64,
            &starting.descriptor.digest_sha256,
        ),
    )
    .map_err(|error| error.to_string())?;
    Ok(state)
}

fn execute_optimizer_once(
    case: &GoldenCaseManifest,
    route: BurnRouteSelection,
    apply_number: u64,
) -> Result<[Vec<u8>; 4], String> {
    let prefix = format!("apply{apply_number:02}");
    let mut state = restore_training_state(case, route, &prefix)?;
    let gradients_artifact = case.load_artifact(&format!("{prefix}_expected_gradient_snapshot"))?;
    let freeze_artifact = case.load_artifact(&format!("{prefix}_freeze_selection"))?;
    let batch_identity = format!("burn-stored-opt:{}:{prefix}", case.roster_id);
    let gradients = import_gradients(
        state.engine(),
        &gradients_artifact.bytes,
        &gradients_artifact.digest_sha256,
        &batch_identity,
    )
    .map_err(|error| error.to_string())?;
    let ordinals = decode_freeze_ordinals(&freeze_artifact.bytes)
        .map_err(|error| format!("freeze selection decode failed: {error:?}"))?;
    let freeze = OptimizerFreezeSelection::new(
        state.configuration().model_configuration(),
        &ordinals,
        &freeze_artifact.digest_sha256,
    )
    .map_err(|error| error.to_string())?;
    state
        .apply_snapshot_gradients(&gradients, &freeze)
        .map_err(|error| error.to_string())?;
    let next_parameters = dump_state(state.engine())
        .map_err(|error| error.to_string())?
        .into_parts()
        .0;
    let (next_descriptor, next_tensorpack, next_ledger, _, _) = dump_optimizer_state(&state)
        .map_err(|error| error.to_string())?
        .into_parts();
    Ok([
        next_parameters,
        next_descriptor,
        next_tensorpack,
        next_ledger,
    ])
}

fn pack_activation_record(
    name: &str,
    shape: &TensorShape,
    values: &[f32],
    dtype: ElementDataType,
) -> Result<TensorRecord, String> {
    let payload = match dtype {
        ElementDataType::BFloat16 => {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            for value in values {
                let bits = convert_scalar(f64::from(*value), BFloat16Bits)
                    .map_err(|error| format!("bf16 encoding failed for {name}: {error}"))?;
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
            bytes
        }
        ElementDataType::Binary32 => values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        _ => return Err(format!("unsupported activation dtype for {name}")),
    };
    TensorRecord::new(
        TensorName::parse(name).map_err(|error| error.to_string())?,
        dtype,
        shape.dimensions().to_vec(),
        payload,
    )
    .map_err(|error| error.to_string())
}
