//! Native `rust_cubecl` graph and optimizer capture helpers for stored-answer judging.

use kamerton_configuration::{AdmittedConfiguration, ExecutionConfiguration, LossIdentity};
use kamerton_contracts::v1::{ElementDataType, TensorShape, decode_freeze_ordinals};
use kamerton_cryptography::sha256_hex;
use kamerton_cubecl::optimizer::{
    OptimizerFreezeSelection, OptimizerStateLoadArtifacts, dump_state as dump_optimizer_state,
    load_state as load_optimizer_state,
};
use kamerton_cubecl::{
    CubeClGraphBackwardResult, CubeClGraphForwardResult, CubeClGraphTarget,
    CubeClOptimizerAllocationPort, CubeClParameterGenerationId, CubeClTrainingState,
    InitializedCubeClEngine, TensorRecord, adopt_gradient_snapshot, backward, capture_parameters,
    capture_training_parameters, dump_state, evaluate_loss, export_activation_cache, forward,
};
use kamerton_host_runner::test_support::bf16_execution_configuration;
use kamerton_tensorpack::TensorName;

use super::stored_answer_suite::tensorpack::fp32_record;
use super::stored_answer_suite::{
    AuthenticatedArtifact, ForwardNameConvention, GoldenCaseManifest, JudgmentEnforcement,
    SliceReport, encode_backward_tensorpack, evaluate_graph_payloads, evaluate_optimizer_payloads,
    project_forward_tensorpack,
};

/// Explicitly selected `rust_cubecl` execution route for stored-answer evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CubeClRoute {
    CpuReference,
    #[cfg(feature = "hip")]
    HipGpu,
}

impl CubeClRoute {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::CpuReference => "cubecl_cpu_reference_bf16",
            #[cfg(feature = "hip")]
            Self::HipGpu => "cubecl_hip_bf16",
        }
    }

    pub(crate) fn open_device(self) -> cubecl::Device {
        match self {
            Self::CpuReference => cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            #[cfg(feature = "hip")]
            Self::HipGpu => cubecl::Device::Hip(cubecl::hip::AmdDevice::default()),
        }
    }

    pub(crate) fn execution_configuration(self) -> Result<ExecutionConfiguration, String> {
        let (backend_id, configuration_id, target_id, device_id) = match self {
            Self::CpuReference => (
                "cubecl_cpu",
                "rust_cubecl_cubecl_cpu_reference_bf16",
                "cpu",
                "cpu_host",
            ),
            #[cfg(feature = "hip")]
            Self::HipGpu => (
                "cubecl_hip",
                "rust_cubecl_cubecl_hip_bf16",
                "hip",
                "hip_device_0",
            ),
        };
        bf16_execution_configuration(
            "rust_cubecl",
            backend_id,
            "project_owned_cubecl",
            configuration_id,
            target_id,
            device_id,
        )
    }
}

/// Forward and backward TensorPacks captured from one `rust_cubecl` execution.
#[derive(PartialEq)]
pub(crate) struct CubeClGraphCapture {
    pub(crate) forward_pack: Vec<u8>,
    pub(crate) backward_pack: Vec<u8>,
}

#[cfg(feature = "hip")]
static HIP_GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn capture_repeatable<T: PartialEq>(
    route: CubeClRoute,
    detail: &str,
    mut run: impl FnMut() -> Result<T, String>,
) -> Result<T, String> {
    #[cfg(feature = "hip")]
    let _gpu_guard = matches!(route, CubeClRoute::HipGpu).then(|| match HIP_GPU_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    });
    let first = run()?;
    if first != run()? {
        return Err(format!(
            "rust_cubecl {} {detail} diverged across repeats",
            route.label()
        ));
    }
    Ok(first)
}

/// Runs one BF16 graph phase twice on `route` and enforces bitwise repeatability.
pub(crate) fn capture_cubecl_graph_phase(
    case: &GoldenCaseManifest,
    route: CubeClRoute,
    phase_id: &str,
) -> Result<CubeClGraphCapture, String> {
    capture_repeatable(
        route,
        &format!("graph {}/{phase_id}", case.roster_id),
        || run_graph_once(case, route, phase_id),
    )
}

/// Runs one BF16 optimizer apply twice on `route` and enforces bitwise repeatability.
pub(crate) fn capture_cubecl_optimizer_apply(
    case: &GoldenCaseManifest,
    route: CubeClRoute,
    apply_number: u64,
) -> Result<[Vec<u8>; 4], String> {
    let label = format!("optimizer {}/apply{apply_number:02}", case.roster_id);
    capture_repeatable(route, &label, || {
        run_optimizer_once(case, route, apply_number)
    })
}

/// Evaluates every graph phase in `phases` for `case` through the ONE canonical judge.
pub(crate) fn run_graph_scenario(
    case: &GoldenCaseManifest,
    route: CubeClRoute,
    phases: &[String],
) -> Result<SliceReport, String> {
    let mut outcomes = Vec::new();
    for phase_id in phases {
        let captured = capture_cubecl_graph_phase(case, route, phase_id)?;
        let report = evaluate_graph_payloads(
            case,
            phase_id,
            &captured.forward_pack,
            &captured.backward_pack,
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
    route: CubeClRoute,
    phases: &[String],
) -> Result<SliceReport, String> {
    let mut outcomes = Vec::new();
    let mut exact_failures = Vec::new();
    for phase_id in phases {
        let apply_number = phase_id
            .strip_prefix("apply")
            .and_then(|digits| digits.parse::<u64>().ok())
            .ok_or_else(|| format!("malformed optimizer phase id {phase_id}"))?;
        let members = capture_cubecl_optimizer_apply(case, route, apply_number)?;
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

fn artifact_parts(artifact: &AuthenticatedArtifact) -> (&[u8], u64, &str) {
    (
        &artifact.bytes,
        artifact.bytes.len() as u64,
        &artifact.digest_sha256,
    )
}

fn bind_configuration(
    case: &GoldenCaseManifest,
    route: CubeClRoute,
) -> Result<AdmittedConfiguration, String> {
    case.admit_bf16_configuration(|_| route.execution_configuration())
}

fn run_graph_once(
    case: &GoldenCaseManifest,
    route: CubeClRoute,
    phase_id: &str,
) -> Result<CubeClGraphCapture, String> {
    let device = route.open_device();
    let configuration = bind_configuration(case, route)?;
    let workload = *configuration
        .workload_configuration()
        .ok_or("missing workload configuration")?;
    let loss_kind = workload.loss_identity().ok_or("missing loss identity")?;
    let parameter_role = if phase_id == "phase01" {
        "initial_parameters".to_owned()
    } else {
        format!("{phase_id}_starting_parameters")
    };
    let parameters = case.load_artifact(&parameter_role)?;
    let mut engine = capture_parameters(
        &device,
        &configuration,
        &parameters.bytes,
        parameters.bytes.len() as u64,
        &parameters.digest_sha256,
    )
    .map_err(|error| error.to_string())?;
    let (input_shape, input_values) = case.load_single_tensor_words(
        "logical_input",
        ElementDataType::Binary32,
        f32::from_le_bytes,
    )?;
    let (target_shape, mean_squared_error_target, cross_entropy_target) =
        decode_target_buffers(case, loss_kind)?;
    let target = build_graph_target(
        &target_shape,
        loss_kind,
        &mean_squared_error_target,
        &cross_entropy_target,
    );
    let batch_identity = format!("cubecl-stored:{}:{phase_id}", case.roster_id);
    let forward_result = forward(
        &mut engine,
        workload,
        &input_shape,
        &input_values,
        &batch_identity,
    )
    .map_err(|error| error.to_string())?;
    let loss_value = evaluate_loss(&engine, &forward_result, &target, &batch_identity)
        .map_err(|error| error.to_string())?;
    let cache = export_activation_cache(
        &engine,
        &forward_result,
        configuration.configuration_sha256(),
    )
    .map_err(|error| error.to_string())?;
    let output_role = match loss_kind {
        LossIdentity::MeanSquaredError => "prediction",
        LossIdentity::SoftmaxCrossEntropy => "logits",
    };
    let forward_pack = assemble_forward_pack(
        case,
        phase_id,
        &forward_result,
        &cache,
        output_role,
        loss_value,
    )?;
    let reverse = backward(&mut engine, &forward_result, &target, &batch_identity)
        .map_err(|error| error.to_string())?;
    if engine.activation_cache().is_some() {
        return Err("rust_cubecl backward left its one-use activation cache unconsumed".into());
    }
    let backward_pack = assemble_backward_pack(&reverse)?;
    Ok(CubeClGraphCapture {
        forward_pack,
        backward_pack,
    })
}

fn decode_target_buffers(
    case: &GoldenCaseManifest,
    loss_kind: LossIdentity,
) -> Result<(TensorShape, Vec<f32>, Vec<u32>), String> {
    match loss_kind {
        LossIdentity::MeanSquaredError => {
            let (s, v) = case.load_single_tensor_words(
                "logical_target",
                ElementDataType::Binary32,
                f32::from_le_bytes,
            )?;
            Ok((s, v, Vec::new()))
        }
        LossIdentity::SoftmaxCrossEntropy => {
            let (s, l) = case.load_single_tensor_words(
                "logical_target",
                ElementDataType::Unsigned32,
                u32::from_le_bytes,
            )?;
            Ok((s, Vec::new(), l))
        }
    }
}

fn build_graph_target<'storage>(
    shape: &'storage TensorShape,
    loss_kind: LossIdentity,
    mse: &'storage [f32],
    labels: &'storage [u32],
) -> CubeClGraphTarget<'storage> {
    match loss_kind {
        LossIdentity::MeanSquaredError => {
            CubeClGraphTarget::MeanSquaredError { shape, values: mse }
        }
        LossIdentity::SoftmaxCrossEntropy => CubeClGraphTarget::SoftmaxCrossEntropy {
            shape,
            class_index: labels,
        },
    }
}

fn assemble_forward_pack(
    case: &GoldenCaseManifest,
    phase_id: &str,
    result: &CubeClGraphForwardResult,
    cache: &[TensorRecord],
    output_role: &str,
    loss_value: f32,
) -> Result<Vec<u8>, String> {
    let mut observed = Vec::with_capacity(cache.len() + 2);
    observed.extend(cache.iter().cloned());
    observed.push(encode_exact_bf16_record(
        output_role,
        result.output_shape(),
        result.output_values(),
    )?);
    observed.push(fp32_record("loss", &[], &[loss_value])?);
    project_forward_tensorpack(
        case,
        phase_id,
        &observed,
        &ForwardNameConvention {
            output_role,
            output_source: output_role,
            final_normalization_source: "final_normalized",
            normalized_suffix: ".normalized",
            residual_suffix: ".next_residual_stream",
        },
    )
}

fn assemble_backward_pack(reverse: &CubeClGraphBackwardResult) -> Result<Vec<u8>, String> {
    let input_gradient = encode_exact_bf16_record(
        "input_gradient",
        reverse.input_gradient_shape(),
        reverse.input_gradient_values(),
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

fn run_optimizer_once(
    case: &GoldenCaseManifest,
    route: CubeClRoute,
    apply_number: u64,
) -> Result<[Vec<u8>; 4], String> {
    let prefix = format!("apply{apply_number:02}");
    let mut training = load_cubecl_training(case, route, &prefix)?;
    let gradients_artifact = case.load_artifact(&format!("{prefix}_expected_gradient_snapshot"))?;
    let freeze_artifact = case.load_artifact(&format!("{prefix}_freeze_selection"))?;
    let gradients = adopt_gradient_snapshot(training.engine(), artifact_parts(&gradients_artifact))
        .map_err(|error| error.to_string())?;
    let ordinals = decode_freeze_ordinals(&freeze_artifact.bytes)
        .map_err(|error| format!("freeze selection decode failed: {error:?}"))?;
    let freeze =
        OptimizerFreezeSelection::new(training.configuration().model_configuration(), &ordinals)
            .map_err(|error| error.to_string())?;
    let next_seed = format!(
        "cubecl-stored-next:{}:{}:{apply_number}",
        case.roster_id,
        training.engine().parameter_generation_id().as_str()
    );
    let next_generation = CubeClParameterGenerationId::parse(&sha256_hex(next_seed.as_bytes()))
        .ok_or("generated next parameter generation digest was malformed")?;
    let candidate = training
        .prepare_optimizer_step(&gradients, &freeze, &next_generation)
        .map_err(|error| error.to_string())?;
    training
        .adopt_optimizer_step(candidate)
        .map_err(|error| error.to_string())?;
    dump_cubecl_members(&training)
}

fn load_cubecl_training(
    case: &GoldenCaseManifest,
    route: CubeClRoute,
    prefix: &str,
) -> Result<CubeClTrainingState, String> {
    let device = route.open_device();
    let configuration = bind_configuration(case, route)?;
    let starting =
        case.load_optimizer_starting_artifacts(prefix, configuration.model_configuration())?;
    let generation = CubeClParameterGenerationId::parse(&starting.parameter_generation_id)
        .ok_or("invalid starting parameter_generation_id")?;
    let engine: InitializedCubeClEngine = capture_training_parameters(
        &device,
        &configuration,
        artifact_parts(&starting.parameters),
        generation,
    )
    .map_err(|error| error.to_string())?;
    let (state, ledger) = {
        let port = CubeClOptimizerAllocationPort::new(&engine);
        let artifacts = OptimizerStateLoadArtifacts::new(
            &starting.descriptor.bytes,
            &starting.state_tensorpack.bytes,
            &starting.ledger.bytes,
            starting.descriptor.bytes.len() as u64,
            &starting.descriptor.digest_sha256,
        );
        load_optimizer_state(
            &configuration,
            engine.parameter_registry(),
            artifacts,
            &port,
        )
        .map_err(|error| error.to_string())?
        .into_parts()
    };
    CubeClTrainingState::new(
        configuration,
        starting.initialization,
        engine,
        state,
        ledger,
    )
    .map_err(|error| error.to_string())
}

fn dump_cubecl_members(training: &CubeClTrainingState) -> Result<[Vec<u8>; 4], String> {
    let next_parameters = dump_state(training.engine())
        .map_err(|e| e.to_string())?
        .into_parts()
        .0;
    let port = CubeClOptimizerAllocationPort::new(training.engine());
    let (desc, pack, ledger, _, _) = dump_optimizer_state(
        training.configuration(),
        training.engine().parameter_registry(),
        training.optimizer_state(),
        training.neuron_reset_ledger(),
        &port,
    )
    .map_err(|error| error.to_string())?
    .into_parts();
    Ok([next_parameters, desc, pack, ledger])
}

fn encode_exact_bf16_record(
    name: &str,
    shape: &TensorShape,
    widened_values: &[f32],
) -> Result<TensorRecord, String> {
    let mut payload = Vec::with_capacity(widened_values.len() * 2);
    for &value in widened_values {
        let bits = value.to_bits();
        if bits & 0xFFFF != 0 {
            return Err(format!(
                "rust_cubecl BF16 output {name} carried non-zero lower mantissa bits"
            ));
        }
        let word = u16::try_from(bits >> 16).map_err(|error| error.to_string())?;
        payload.extend_from_slice(&word.to_le_bytes());
    }
    TensorRecord::new(
        TensorName::parse(name).map_err(|error| error.to_string())?,
        ElementDataType::BFloat16,
        shape.dimensions().to_vec(),
        payload,
    )
    .map_err(|error| error.to_string())
}
