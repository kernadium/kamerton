//! Resident/private versus published training over loaded noninitial state, with real readback controls.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant};
use kamerton_contracts::v1::TensorShape;
use kamerton_cryptography::sha256_hex;

use super::CubeClTrainingState;
use super::when_training_state_is_composed_tests::{
    material_provider, training_from_configuration,
};
use crate::engine::optimizer_reset_test_support::{
    ACTION_SHA256, POLICY_SHA256, reset_configuration,
};
use crate::engine::test_support::next_generation;
use crate::optimizer::{OptimizerFreezeSelection, OptimizerResetCoordinate};
use crate::{CubeClGraphTarget, CubeClOptimizerAllocationPort, dump_state};

type State = CubeClTrainingState;

#[test]
fn should_keep_all_training_payloads_resident_with_exact_public_boundary_equivalence()
-> Result<(), Box<dyn Error>> {
    // Given: loaded nonzero moments/ages, both storage modes and both optimizer representations.
    // When: every existing dtype, optimizer and loss combination compares resident and public boundaries.
    for variant in [
        OptimizerVariant::AdamW32,
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
    ] {
        for dtype in ["fp32", "bf16"] {
            for loss in ["mean_squared_error", "softmax_cross_entropy"] {
                compare(variant, dtype, loss)?;
            }
        }
    }
    // Then: all helper checks retain stored-bit equivalence and bounded transfer receipts.
    Ok(())
}

fn expected_uploads_per_step(variant: OptimizerVariant, loss: &str) -> usize {
    let graph = if loss == "mean_squared_error" { 2 } else { 3 };
    let codebooks = match variant {
        OptimizerVariant::AdamW32 => 0,
        OptimizerVariant::HybridBlockwiseAdamW8Bit => 2,
    };
    // Graph uploads (2 MSE or 3 CE) + 1 active-cohort mask + 2 q8 codebooks (q8 only).
    graph + 1 + codebooks
}

fn compare(variant: OptimizerVariant, dtype: &str, loss: &str) -> Result<(), Box<dyn Error>> {
    let width = if variant == OptimizerVariant::AdamW32 {
        2
    } else {
        64
    };
    let mut resident = training_from_configuration(
        &cubecl::Device::Cpu(CpuDevice),
        configuration(width, variant, dtype, loss)?,
    )?;
    let mut published = training_from_configuration(
        &cubecl::Device::Cpu(CpuDevice),
        configuration(width, variant, dtype, loss)?,
    )?;
    for step in 0..3 {
        // When: empty, mixed and all-frozen updates run on changed batches under matching authority.
        let frozen = match step {
            0 => vec![],
            1 => vec![0],
            _ => (0..resident.optimizer_state().cohort_ages().cohort_count()).collect(),
        };
        crate::transfer_observation::take();
        let resident_loss = update(&mut resident, width, loss, step, &frozen, true)?;
        let reads = crate::transfer_observation::take();
        // Then: status words and scalar loss are the only device-to-host observations per step,
        // while uploads cover graph inputs/targets (2 MSE or 3 CE) + 1 active-cohort mask + 2 q8 codebooks.
        let uploads_per_step = expected_uploads_per_step(variant, loss);
        assert_eq!(
            reads,
            crate::transfer_observation::Counts {
                scalar_losses: 1,
                host_uploads: uploads_per_step,
                ..Default::default()
            },
            "{variant:?}/{dtype}/{loss}/{step}"
        );
        assert!(resident.engine().parameter_fingerprint().is_none());
        let published_loss = update(&mut published, width, loss, step, &frozen, false)?;
        let public_reads = crate::transfer_observation::take();
        assert!(public_reads.graph_payloads > 1, "positive readback control");
        assert_eq!(resident_loss.to_bits(), published_loss.to_bits());
        assert_boundary_equal(&resident, &published)?;
        let boundary_reads = crate::transfer_observation::take();
        assert!(boundary_reads.parameter_payloads > 0 && boundary_reads.optimizer_payloads > 0);
        if step == 0 {
            // A real reset in the sequence must not sever predecessor/ledger or loaded-state joins.
            for state in [&mut resident, &mut published] {
                let provider = material_provider(state);
                let reset = state.prepare_optimizer_reset(
                    &[OptimizerResetCoordinate::new(0, 0)],
                    (ACTION_SHA256, Some(POLICY_SHA256)),
                    &provider,
                    &next_generation("resident-reset")?,
                )?;
                state.adopt_optimizer_reset(reset)?;
            }
            assert_boundary_equal(&resident, &published)?;
        }
    }
    Ok(())
}

fn update(
    state: &mut State,
    width: i32,
    loss: &str,
    step: usize,
    frozen: &[u64],
    resident: bool,
) -> Result<f32, Box<dyn Error>> {
    let shape = TensorShape::new(&[1, width as u64])?;
    let class_shape = TensorShape::new(&[1])?;
    let input = (0..width)
        .map(|index| (index as f32 + step as f32 - 0.5) / 256.0)
        .collect::<Vec<_>>();
    let targets = vec![0.125; width as usize];
    let target = if loss == "mean_squared_error" {
        CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &targets,
        }
    } else {
        CubeClGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &[1],
        }
    };
    let freeze =
        OptimizerFreezeSelection::new(state.configuration().model_configuration(), frozen)?;
    let next = next_generation(&format!("resident-step-{step}"))?;
    let (loss, candidate) = if resident {
        let forward = state.forward_resident(&shape, &input, "resident-batch")?;
        let backward = state.backward_resident(&forward, &target, "resident-batch")?;
        (
            backward.loss(),
            state.prepare_optimizer_step(backward.gradient_registry(), &freeze, &next)?,
        )
    } else {
        let forward = state.forward(&shape, &input, "resident-batch")?;
        let backward = state.backward(&forward, &target, "resident-batch")?;
        (
            backward.loss(),
            state.prepare_optimizer_step(backward.gradient_registry(), &freeze, &next)?,
        )
    };
    state.adopt_optimizer_step(candidate)?;
    Ok(loss)
}

fn assert_boundary_equal(left: &State, right: &State) -> Result<(), Box<dyn Error>> {
    let left_parameters = dump_state(left.engine())?;
    let right_parameters = dump_state(right.engine())?;
    assert_eq!(left_parameters.bytes(), right_parameters.bytes());
    assert_eq!(
        left_parameters.artifact().parameter_fingerprint(),
        right_parameters.artifact().parameter_fingerprint()
    );
    assert_eq!(
        left.engine().parameter_generation_id(),
        right.engine().parameter_generation_id()
    );
    let snapshot = |state: &State| {
        crate::optimizer::dump_state(
            state.configuration(),
            state.engine().parameter_registry(),
            state.optimizer_state(),
            state.neuron_reset_ledger(),
            &CubeClOptimizerAllocationPort::new(state.engine()),
        )
        .map(|dump| dump.into_parts())
    };
    let (a, b, c, _, _) = snapshot(left)?;
    let (x, y, z, _, _) = snapshot(right)?;
    assert_eq!((a, b, c), (x, y, z));
    Ok(())
}

pub(crate) fn configuration(
    width: i32,
    variant: OptimizerVariant,
    dtype: &str,
    loss: &str,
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
        .replace("mean_squared_error", loss)
        .into_bytes();
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

struct CyclicStepValues {
    input: Vec<f32>,
    targets: Vec<f32>,
    class_index: [u32; 1],
    next: crate::CubeClParameterGenerationId,
}

fn cyclic_step_values(width: i32, step_index: usize) -> Result<CyclicStepValues, Box<dyn Error>> {
    let ordinal = step_index % 2;
    let input: Vec<f32> = (0..width)
        .map(|i| (i as f32 + ordinal as f32 - 0.5) / 256.0)
        .collect();
    let targets = vec![0.125_f32; width as usize];
    let next = next_generation(&format!("cyclic-step-{step_index}"))?;
    Ok(CyclicStepValues {
        input,
        targets,
        class_index: [ordinal as u32],
        next,
    })
}

fn cyclic_target<'a>(
    loss: &str,
    shape: &'a TensorShape,
    class_shape: &'a TensorShape,
    values: &'a CyclicStepValues,
) -> CubeClGraphTarget<'a> {
    if loss == "mean_squared_error" {
        CubeClGraphTarget::MeanSquaredError {
            shape,
            values: &values.targets,
        }
    } else {
        CubeClGraphTarget::SoftmaxCrossEntropy {
            shape: class_shape,
            class_index: &values.class_index,
        }
    }
}

fn run_six_cyclic_steps<T>(
    width: i32,
    loss: &str,
    shape: &TensorShape,
    class_shape: &TensorShape,
    mut step: impl FnMut(
        &[f32],
        &CubeClGraphTarget<'_>,
        &crate::CubeClParameterGenerationId,
    ) -> Result<T, Box<dyn Error>>,
) -> Result<T, Box<dyn Error>> {
    let mut last = None;
    for step_index in 0..6_usize {
        let values = cyclic_step_values(width, step_index)?;
        let target = cyclic_target(loss, shape, class_shape, &values);
        last = Some(step(&values.input, &target, &values.next)?);
    }
    last.ok_or_else(|| "cyclic steps produced no result".into())
}

#[rstest::rstest]
#[case::bf16_hybrid_mse(
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    "bf16",
    "mean_squared_error"
)]
#[case::fp32_adamw_ce(OptimizerVariant::AdamW32, "fp32", "softmax_cross_entropy")]
fn should_defer_scalar_loss_readback_during_cyclic_run_and_match_eager(
    #[case] variant: OptimizerVariant,
    #[case] dtype: &str,
    #[case] loss: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: identical CPU CubeCL training owners for deferred cyclic steps vs eager resident steps.
    let width = if variant == OptimizerVariant::AdamW32 {
        2
    } else {
        64
    };
    let device = cubecl::Device::Cpu(CpuDevice);
    let mut deferred =
        training_from_configuration(&device, configuration(width, variant, dtype, loss)?)?;
    let mut eager =
        training_from_configuration(&device, configuration(width, variant, dtype, loss)?)?;
    let shape = TensorShape::new(&[1, width as u64])?;
    let class_shape = TensorShape::new(&[1])?;
    let freeze =
        OptimizerFreezeSelection::new(deferred.configuration().model_configuration(), &[])?;
    // When: six wrapped deferred steps finish on non-zero pair 1 with zero mid-step counter resets.
    crate::transfer_observation::take();
    crate::graph_support::take_status_reads();
    let final_deferred_loss =
        run_six_cyclic_steps(width, loss, &shape, &class_shape, |input, target, next| {
            advance_deferred_step(&mut deferred, &shape, input, target, &freeze, next)
        })?;
    let deferred_run_counts = crate::transfer_observation::take();
    let deferred_status_reads = crate::graph_support::take_status_reads();
    let observed_loss = final_deferred_loss.read(deferred.engine().client())?;
    let finish_read_counts = crate::transfer_observation::take();

    // And: six eager resident steps run as positive control without mid-step counter resets.
    crate::graph_support::take_status_reads();
    let final_eager_loss =
        run_six_cyclic_steps(width, loss, &shape, &class_shape, |input, target, next| {
            advance_eager_step(&mut eager, &shape, input, target, &freeze, next)
        })?;
    let eager_run_counts = crate::transfer_observation::take();
    let eager_status_reads = crate::graph_support::take_status_reads();

    // Then: deferred RUN performs 0 scalar loss reads, 2 pass status reads per step (forward +
    // backward), and exact host uploads per step (graph 2 MSE / 3 CE + 1 active-cohort mask +
    // 2 q8 codebooks under hybrid_blockwise_adamw8bit); FINISH reads 1 scalar loss; eager RUN
    // performs 6 scalar loss reads; and final state matches.
    let expected_uploads = 6 * expected_uploads_per_step(variant, loss);
    assert_eq!(deferred_status_reads, 12);
    assert_eq!(
        deferred_run_counts,
        crate::transfer_observation::Counts {
            host_uploads: expected_uploads,
            ..Default::default()
        }
    );
    assert_eq!(
        finish_read_counts,
        crate::transfer_observation::Counts {
            scalar_losses: 1,
            ..Default::default()
        }
    );
    assert_eq!(eager_status_reads, 12);
    assert_eq!(
        eager_run_counts,
        crate::transfer_observation::Counts {
            scalar_losses: 6,
            host_uploads: expected_uploads,
            ..Default::default()
        }
    );
    assert_eq!(observed_loss.to_bits(), final_eager_loss.to_bits());
    assert_boundary_equal(&deferred, &eager)?;
    Ok(())
}

fn advance_deferred_step(
    training: &mut CubeClTrainingState,
    shape: &TensorShape,
    input: &[f32],
    target: &CubeClGraphTarget<'_>,
    freeze: &OptimizerFreezeSelection,
    next: &crate::CubeClParameterGenerationId,
) -> Result<crate::engine::CubeClResidentLoss, Box<dyn Error>> {
    let forward = training.forward_resident(shape, input, "cyclic-batch")?;
    let backward = training.backward_resident_deferred(&forward, target, "cyclic-batch")?;
    let candidate = training.prepare_optimizer_step(backward.gradient_registry(), freeze, next)?;
    training.adopt_optimizer_step(candidate)?;
    Ok(backward.into_loss())
}

fn advance_eager_step(
    training: &mut CubeClTrainingState,
    shape: &TensorShape,
    input: &[f32],
    target: &CubeClGraphTarget<'_>,
    freeze: &OptimizerFreezeSelection,
    next: &crate::CubeClParameterGenerationId,
) -> Result<f32, Box<dyn Error>> {
    let forward = training.forward_resident(shape, input, "cyclic-batch")?;
    let backward = training.backward_resident(&forward, target, "cyclic-batch")?;
    let loss = backward.loss();
    let candidate = training.prepare_optimizer_step(backward.gradient_registry(), freeze, next)?;
    training.adopt_optimizer_step(candidate)?;
    Ok(loss)
}

#[test]
fn should_gate_nonfinite_deferred_step_without_scalar_loss_readback() -> Result<(), Box<dyn Error>>
{
    // Given: a BF16 Hybrid MSE CPU CubeCL owner whose per-element differences and squares remain
    // finite (~2.25e38 < f32::MAX) while their 64-element sum overflows specifically in loss_tensor.
    let width = 64_i32;
    let device = cubecl::Device::Cpu(CpuDevice);
    let mut deferred = training_from_configuration(
        &device,
        configuration(
            width,
            OptimizerVariant::HybridBlockwiseAdamW8Bit,
            "bf16",
            "mean_squared_error",
        )?,
    )?;
    let shape = TensorShape::new(&[1, width as u64])?;
    let input = vec![0.25_f32; width as usize];
    let overflow_target = vec![1.5e19_f32; width as usize];
    let target = CubeClGraphTarget::MeanSquaredError {
        shape: &shape,
        values: &overflow_target,
    };

    // When: deferred backward evaluates the reduction-overflowing target.
    crate::transfer_observation::take();
    let forward = deferred.forward_resident(&shape, &input, "nonfinite-deferred")?;
    let refused = deferred.backward_resident_deferred(&forward, &target, "nonfinite-deferred");

    // Then: device finiteness gating refuses specifically at MeanSquaredErrorLoss with zero scalar reads.
    assert!(matches!(
        refused,
        Err(crate::CubeClGraphBackwardError::Graph(
            crate::CubeClGraphError::NonFiniteMaterialized {
                stage: crate::CubeClGraphStage::MeanSquaredErrorLoss,
                ..
            }
        ))
    ));
    assert_eq!(
        crate::transfer_observation::take(),
        crate::transfer_observation::Counts {
            host_uploads: 2,
            ..Default::default()
        }
    );
    Ok(())
}
