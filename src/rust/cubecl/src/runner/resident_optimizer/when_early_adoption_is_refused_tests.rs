//! OPTIMIZER_DEVICE_EARLY_ADOPTION controls over actual runtime operations and private candidates.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant, configuration_sha256};
use kamerton_contracts::v1::TensorShape;

use super::failure_control_port::{FailureControlPort, FailureKind};
use crate::backend_adapter::CubeClResidentOptimizerPort;
use crate::engine::optimizer_reset_test_support::reset_configuration;
use crate::engine::test_support::next_generation;
use crate::optimizer::resident_step::{ResidentStepInputs, execute_step};
use crate::optimizer::{OptimizerFreezeSelection, OptimizerStateDump, OptimizerStepError};
use crate::runner::when_training_state_is_composed_tests::training_from_configuration;
use crate::{CubeClGraphTarget, CubeClOptimizerAllocationPort, CubeClTrainingState};

const FAILURE_KINDS: [FailureKind; 5] = [
    FailureKind::Allocation,
    FailureKind::Upload,
    FailureKind::Launch,
    FailureKind::NonfiniteStatus,
    FailureKind::Completion,
];

#[derive(Debug, Eq, PartialEq)]
struct SourceSnapshot {
    parameters: Vec<u8>,
    generation: String,
    fingerprint: Option<crate::CubeClParameterGenerationId>,
    optimizer: OptimizerStateDump,
}

#[test]
fn should_preserve_every_live_owner_when_cpu_resident_operations_refuse()
-> Result<(), Box<dyn Error>> {
    // Given: loaded noninitial moments and ages in both storage modes and both optimizer layouts.

    // When: each of the five operation kinds refuses early and after earlier buffers succeed.
    exercise_cases(&cubecl::Device::Cpu(CpuDevice))?;

    // Then: each cell kept parameters/state/ledger/generation unchanged and allowed clean recovery.
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_preserve_every_live_owner_when_hip_resident_operations_refuse()
-> Result<(), Box<dyn Error>> {
    use cubecl::hip::AmdDevice;
    // Given: the same controls on the physical selected HIP client.
    // When: the entire private-candidate refusal matrix executes there.
    exercise_cases(&cubecl::Device::Hip(AmdDevice::default()))?;
    // Then: the same live-owner and clean-recovery assertions hold, without a host fallback.
    Ok(())
}

fn exercise_cases(device: &cubecl::Device) -> Result<(), Box<dyn Error>> {
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        for dtype in ["fp32", "bf16"] {
            exercise(device, variant, dtype)?;
        }
    }
    Ok(())
}

fn exercise(
    device: &cubecl::Device,
    variant: OptimizerVariant,
    dtype: &str,
) -> Result<(), Box<dyn Error>> {
    let width = if variant == OptimizerVariant::AdamW32 {
        2
    } else {
        64
    };
    let configuration = configuration(width, variant, dtype)?;
    let mut state = training_from_configuration(device, configuration)?;
    let shape = TensorShape::new(&[1, u64::try_from(width)?])?;
    let input = (0..width)
        .map(|index| (index as f32 - 0.5) / 256.0)
        .collect::<Vec<_>>();
    let target = vec![0.0; usize::try_from(width)?];
    let prediction = state.forward(&shape, &input, "early-adoption-control")?;
    let backward = state.backward(
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &target,
        },
        "early-adoption-control",
    )?;
    let gradients = backward.gradient_registry();
    let freeze = OptimizerFreezeSelection::new(state.configuration().model_configuration(), &[])?;
    let next = next_generation("early-adoption-control-next")?;
    let before = snapshot(&state)?;
    refuse_every_kind(
        &state,
        gradients,
        &freeze,
        &next,
        &before,
        &format!("{variant:?}/{dtype}"),
    )?;
    let recovery = state.prepare_optimizer_step(gradients, &freeze, &next)?;
    state.adopt_optimizer_step(recovery)?;
    assert_eq!(state.engine().parameter_generation_id(), &next);
    Ok(())
}

fn refuse_every_kind(
    state: &CubeClTrainingState,
    gradients: &crate::CubeClGradientRegistry<impl Sized>,
    freeze: &OptimizerFreezeSelection,
    next: &crate::CubeClParameterGenerationId,
    before: &SourceSnapshot,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    let parameters = state
        .engine()
        .parameter_registry()
        .entries()
        .iter()
        .map(|entry| entry.tensor())
        .collect::<Vec<_>>();
    let gradient_buffers = gradients
        .entries()
        .iter()
        .map(|entry| entry.tensor())
        .collect::<Vec<_>>();
    let optimizer = state
        .configuration()
        .optimizer_configuration()
        .ok_or("optimizer")?;
    for kind in FAILURE_KINDS {
        let upload_limit = match (kind, optimizer.optimizer_variant()) {
            (FailureKind::Upload, OptimizerVariant::AdamW32) => &[1_usize][..],
            (FailureKind::Upload, OptimizerVariant::HybridBlockwiseAdamW8Bit) => &[1_usize, 3][..],
            _ => &[1_usize, 4][..],
        };
        for &fail_on in upload_limit {
            let port = FailureControlPort::new(
                CubeClResidentOptimizerPort::new(state.engine()),
                kind,
                fail_on,
            );
            let observed = execute_step(
                &port,
                ResidentStepInputs {
                    model: state.configuration().model_configuration(),
                    optimizer,
                    parameters: state.engine().parameter_registry(),
                    gradients,
                    state: state.optimizer_state(),
                    parameter_buffers: &parameters,
                    gradient_buffers: &gradient_buffers,
                    freeze,
                    next_generation: next.as_str(),
                },
            );
            assert!(
                matches_expected_refusal(kind, observed.err()),
                "{kind:?} phase{fail_on}"
            );
            assert!(port.reached_failure(), "{kind:?} control was not reached");
            if fail_on > 1 {
                assert!(port.successful_allocations() > 0);
            }
            if matches!(kind, FailureKind::NonfiniteStatus | FailureKind::Completion) {
                assert!(port.successful_operations() > 0);
            }
            assert_eq!(&snapshot(state)?, before, "{label}/{kind:?}/{fail_on}");
            println!(
                "EARLY_ADOPTION {label} {kind:?} phase{fail_on} successful_allocations={} successful_operations={} source_unchanged",
                port.successful_allocations(),
                port.successful_operations()
            );
        }
    }

    Ok(())
}

fn matches_expected_refusal(kind: FailureKind, observed: Option<OptimizerStepError>) -> bool {
    matches!(
        (kind, observed),
        (
            FailureKind::Allocation,
            Some(OptimizerStepError::AllocationFailed)
        ) | (
            FailureKind::NonfiniteStatus,
            Some(OptimizerStepError::NonFinite(
                "injected resident device status"
            )),
        ) | (
            FailureKind::Upload,
            Some(OptimizerStepError::Runtime {
                operation: "injected resident upload",
                ..
            }),
        ) | (
            FailureKind::Launch,
            Some(OptimizerStepError::Runtime {
                operation: "injected resident launch",
                ..
            }),
        ) | (
            FailureKind::Completion,
            Some(OptimizerStepError::Runtime {
                operation: "injected resident completion",
                ..
            }),
        )
    )
}

fn configuration(
    width: i32,
    variant: OptimizerVariant,
    dtype: &str,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let source = String::from_utf8(reset_configuration(width, width, variant)?.serialize()?)?;
    let bytes = source
        .replace(
            "\"compute_dtype\":\"fp32\"",
            &format!("\"compute_dtype\":\"{dtype}\""),
        )
        .replace(
            "\"storage_dtype\":\"fp32\"",
            &format!("\"storage_dtype\":\"{dtype}\""),
        )
        .into_bytes();
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &configuration_sha256(&bytes),
    )?)
}

fn snapshot(state: &CubeClTrainingState) -> Result<SourceSnapshot, Box<dyn Error>> {
    let parameters = crate::dump_state(state.engine())?;
    let optimizer = crate::optimizer::dump_state(
        state.configuration(),
        state.engine().parameter_registry(),
        state.optimizer_state(),
        state.neuron_reset_ledger(),
        &CubeClOptimizerAllocationPort::new(state.engine()),
    )?;
    Ok(SourceSnapshot {
        parameters: parameters.bytes().to_vec(),
        generation: state.engine().parameter_generation_id().as_str().to_owned(),
        fingerprint: state.engine().parameter_fingerprint().cloned(),
        optimizer,
    })
}
