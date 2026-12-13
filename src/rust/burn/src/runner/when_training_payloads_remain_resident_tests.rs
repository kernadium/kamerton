//! Shared resident-versus-public trajectory controls; CPU evidence never implies a GPU PASS.

use super::*;
use crate::backend_adapter::training_configuration;
use crate::engine::dump_state;
use crate::optimizer::OptimizerFreezeSelection;
use crate::transfer_observation::{Counts, take};
use kamerton_configuration::{
    AdmittedConfiguration, OptimizerVariant, configuration_sha256, parse_configuration,
    validate_configuration,
};
use std::error::Error;

#[cfg(feature = "cpu")]
mod when_ordinary_training_prefixes_are_compared_tests;

#[rstest::rstest]
#[case::adamw_mse(OptimizerVariant::AdamW32, "mean_squared_error")]
#[case::adamw_ce(OptimizerVariant::AdamW32, "softmax_cross_entropy")]
#[case::q8_mse(OptimizerVariant::HybridBlockwiseAdamW8Bit, "mean_squared_error")]
#[case::q8_ce(OptimizerVariant::HybridBlockwiseAdamW8Bit, "softmax_cross_entropy")]
#[cfg(feature = "rocm")]
fn should_retain_prediction_and_state_payloads_across_every_requested_native_training_step(
    #[case] variant: OptimizerVariant,
    #[case] loss: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: separate physical owners for both optimizer representations and both configured losses.
    compare(variant, loss, None)?;
    // When: each helper executes three distinct batches with empty, mixed and complete freezes.
    // Then: exact trajectories and final checkpoint bytes match the existing public composition.
    Ok(())
}

#[rstest::rstest]
#[case::bf16_adamw_mse("bf16", OptimizerVariant::AdamW32, "mean_squared_error")]
#[case::bf16_adamw_ce("bf16", OptimizerVariant::AdamW32, "softmax_cross_entropy")]
#[case::bf16_q8_mse(
    "bf16",
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    "mean_squared_error"
)]
#[case::bf16_q8_ce(
    "bf16",
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    "softmax_cross_entropy"
)]
#[case::fp32_adamw_mse("fp32", OptimizerVariant::AdamW32, "mean_squared_error")]
#[case::fp32_adamw_ce("fp32", OptimizerVariant::AdamW32, "softmax_cross_entropy")]
#[case::fp32_q8_mse(
    "fp32",
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    "mean_squared_error"
)]
#[case::fp32_q8_ce(
    "fp32",
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    "softmax_cross_entropy"
)]
#[cfg(feature = "cpu")]
fn should_retain_cpu_payloads_across_both_stores_losses_and_freeze_selections(
    #[case] dtype: &str,
    #[case] variant: OptimizerVariant,
    #[case] loss: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: both CPU stores and existing mandatory optimizer/loss fixtures.
    // When: the same trajectory executes empty, mixed and complete freezes.
    compare(variant, loss, Some(dtype))?;
    // Then: bounded readbacks, exact trajectories and checkpoint bytes match public composition.
    Ok(())
}

fn configuration(
    variant: OptimizerVariant,
    loss: &str,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let base = training_configuration(variant)?;
    let current = base
        .workload_configuration()
        .ok_or("workload")?
        .loss_identity()
        .ok_or("loss")?;
    let current = match current {
        kamerton_configuration::LossIdentity::MeanSquaredError => "mean_squared_error",
        kamerton_configuration::LossIdentity::SoftmaxCrossEntropy => "softmax_cross_entropy",
    };
    let bytes = String::from_utf8(base.serialize()?)?
        .replace(current, loss)
        .into_bytes();
    let identity = configuration_sha256(&bytes);
    Ok(validate_configuration(parse_configuration(
        &bytes,
        bytes.len() as u64,
        &identity,
    )?)?)
}

fn owner(
    configuration: AdmittedConfiguration,
    dtype: Option<&str>,
) -> Result<BurnTrainingState, Box<dyn Error>> {
    #[cfg(feature = "cpu")]
    let configuration = if let Some(dtype) = dtype {
        crate::test_support::with_execution(
            configuration,
            &crate::engine::when_cpu_graph_is_executed_tests::execution(dtype),
        )?
    } else {
        configuration
    };
    #[cfg(not(feature = "cpu"))]
    if let Some(dtype) = dtype {
        return Err(format!("CPU test route is not compiled: {dtype}").into());
    }
    let engine = crate::engine::initialize_selected_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;
    crate::test_support::training_state(configuration, engine)
}

pub(super) fn expected_step_uploads(state: &BurnTrainingState) -> usize {
    // 2 graph pair tensors (input + target) + 1 age mask + 1 mask per parameter tensor.
    2 + 1 + state.optimizer_state().parameter_states().len()
}

pub(super) fn one_time_codebook_uploads(variant: OptimizerVariant) -> usize {
    match variant {
        OptimizerVariant::AdamW32 => 0,
        OptimizerVariant::HybridBlockwiseAdamW8Bit => 2,
    }
}

fn compare(
    variant: OptimizerVariant,
    loss: &str,
    dtype: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let mut resident = owner(configuration(variant, loss)?, dtype)?;
    let mut public = owner(configuration(variant, loss)?, dtype)?;
    let step_uploads = expected_step_uploads(&resident);
    let initial_codebooks = one_time_codebook_uploads(variant);
    for ordinal in 0..3 {
        let cohorts = resident.optimizer_state().cohort_ages().cohort_count();
        let frozen = match ordinal {
            0 => vec![],
            1 => vec![0],
            _ => (0..cohorts).collect(),
        };
        take();
        let resident_loss = step(&mut resident, ordinal, &frozen, true)?;
        assert_eq!(
            take(),
            Counts {
                scalar_losses: 1,
                host_uploads: step_uploads + if ordinal == 0 { initial_codebooks } else { 0 },
                ..Counts::default()
            }
        );
        let public_loss = step(&mut public, ordinal, &frozen, false)?;
        assert!(
            take().predictions > 0,
            "real public-forward positive readback control"
        );
        assert_eq!(resident_loss.to_bits(), public_loss.to_bits());
        assert_eq!(
            resident.engine().parameter_generation_id(),
            public.engine().parameter_generation_id()
        );
        assert_eq!(
            resident
                .optimizer_state()
                .cohort_ages()
                .update_count_value(),
            ordinal as u64 + 1
        );
        assert_eq!(
            resident.generation_ledger_payload(),
            public.generation_ledger_payload()
        );
        assert!(resident.activation_cache().is_none());
        assert_eq!(dump_state(resident.engine())?, dump_state(public.engine())?);
        assert_eq!(
            dump_optimizer_state(&resident)?,
            dump_optimizer_state(&public)?
        );
        let boundary = take();
        assert!(
            boundary.parameters > 0 && boundary.optimizer > 0,
            "real final-checkpoint positive controls"
        );
    }
    Ok(())
}

fn step(
    state: &mut BurnTrainingState,
    ordinal: usize,
    frozen: &[u64],
    resident: bool,
) -> Result<f32, Box<dyn Error>> {
    let shapes = step_shapes(state)?;
    let input = (0..shapes.input.element_count())
        .map(|index| ((index % 7) as f32 + ordinal as f32 - 3.0) * 0.125)
        .collect::<Vec<_>>();
    let targets = (0..shapes.output.element_count())
        .map(|index| ((index % 5) as f32 - 2.0) * 0.25)
        .collect::<Vec<_>>();
    let classes = (0..shapes.batch_size)
        .map(|index| ((index as usize + ordinal) % shapes.output_width) as u32)
        .collect::<Vec<_>>();
    let target = graph_target(&shapes, &targets, &classes);
    let freeze = selection(state, frozen)?;
    let identity = format!("resident-batch-{ordinal}");
    let candidate = if resident {
        let forward = state.forward_resident(&shapes.input, &input, &identity)?;
        state.prepare_resident_training_step(&forward, &target, &identity, &freeze)?
    } else {
        let forward = state.forward(&shapes.input, &input, &identity)?;
        state.prepare_training_step_with_freeze(&forward, &target, &identity, &freeze)?
    };
    let loss = candidate.loss();
    state.adopt_training_step(candidate)?;
    Ok(loss)
}

fn selection(
    state: &BurnTrainingState,
    frozen: &[u64],
) -> Result<OptimizerFreezeSelection, Box<dyn Error>> {
    use kamerton_contracts::v1::{
        canonicalize_protocol_json, decode_freeze_ordinals,
        snapshot_json::{array, object, string},
    };
    let bytes = canonicalize_protocol_json(&object(vec![(
        "frozen_cohort_ordinals",
        array(frozen.iter().map(string)),
    )]))?;
    let ordinals = decode_freeze_ordinals(&bytes).map_err(|_| "canonical freeze leaf")?;
    Ok(OptimizerFreezeSelection::new(
        state.configuration().model_configuration(),
        &ordinals,
        &kamerton_cryptography::sha256_hex(&bytes),
    )?)
}

struct StepShapes {
    input: TensorShape,
    output: TensorShape,
    class: TensorShape,
    loss_identity: kamerton_configuration::LossIdentity,
    batch_size: i32,
    output_width: usize,
}

fn step_shapes(state: &BurnTrainingState) -> Result<StepShapes, Box<dyn Error>> {
    let model = *state.configuration().model_configuration();
    let workload = *state
        .configuration()
        .workload_configuration()
        .ok_or("workload")?;
    Ok(StepShapes {
        input: TensorShape::new(&[workload.batch_size() as u64, model.input_width() as u64])?,
        output: TensorShape::new(&[workload.batch_size() as u64, model.output_width() as u64])?,
        class: TensorShape::new(&[workload.batch_size() as u64])?,
        loss_identity: workload.loss_identity().ok_or("loss")?,
        batch_size: workload.batch_size(),
        output_width: model.output_width() as usize,
    })
}

fn graph_target<'a>(
    shapes: &'a StepShapes,
    targets: &'a [f32],
    classes: &'a [u32],
) -> BurnGraphTarget<'a> {
    match shapes.loss_identity {
        kamerton_configuration::LossIdentity::MeanSquaredError => {
            BurnGraphTarget::MeanSquaredError {
                shape: &shapes.output,
                values: targets,
            }
        }
        kamerton_configuration::LossIdentity::SoftmaxCrossEntropy => {
            BurnGraphTarget::SoftmaxCrossEntropy {
                shape: &shapes.class,
                class_index: classes,
            }
        }
    }
}

#[cfg(feature = "cpu")]
#[rstest::rstest]
#[case::bf16_hybrid_mse(
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    "mean_squared_error",
    "bf16"
)]
#[case::fp32_adamw_ce(OptimizerVariant::AdamW32, "softmax_cross_entropy", "fp32")]
fn should_defer_scalar_loss_readback_during_cyclic_run_and_match_eager(
    #[case] variant: OptimizerVariant,
    #[case] loss: &str,
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: identical CPU owners for deferred cyclic steps versus eager resident steps.
    let mut deferred = owner(configuration(variant, loss)?, Some(dtype))?;
    let mut eager = owner(configuration(variant, loss)?, Some(dtype))?;
    let shapes = step_shapes(&deferred)?;
    let freeze = selection(&deferred, &[])?;

    // When: six wrapped steps finish on non-zero pair 1 with deferred loss; scalar loss reads once.
    take();
    let mut final_deferred_loss = None;
    let mut final_eager_loss = 0.0_f32;
    for step_index in 0..6_usize {
        let ordinal = step_index % 2;
        let input: Vec<f32> = (0..shapes.input.element_count())
            .map(|i| ((i % 7) as f32 + ordinal as f32 - 3.0) * 0.125)
            .collect();
        let targets: Vec<f32> = (0..shapes.output.element_count())
            .map(|i| ((i % 5) as f32 - 2.0) * 0.25)
            .collect();
        let classes: Vec<u32> = (0..shapes.batch_size)
            .map(|i| ((i as usize + ordinal) % shapes.output_width) as u32)
            .collect();
        let target = graph_target(&shapes, &targets, &classes);
        let identity = format!("cyclic-step-{step_index}");
        let forward = deferred.forward_resident(&shapes.input, &input, &identity)?;
        let candidate = deferred
            .prepare_resident_training_step_deferred(&forward, &target, &identity, &freeze)?;
        final_deferred_loss = Some(deferred.adopt_deferred_training_step(candidate)?);
        let eager_forward = eager.forward_resident(&shapes.input, &input, &identity)?;
        let eager_candidate =
            eager.prepare_resident_training_step(&eager_forward, &target, &identity, &freeze)?;
        final_eager_loss = eager_candidate.loss();
        eager.adopt_training_step(eager_candidate)?;
    }
    // Only the 6 eager control steps read scalar loss (6); deferred RUN read 0 scalar losses,
    // while each of the 12 steps uploads 2 pair tensors plus 1 + P cohort-activity masks, plus
    // 2 one-time q8 codebooks per fresh owner cached via OnceCell under hybrid_blockwise_adamw8bit.
    assert_eq!(
        take(),
        Counts {
            scalar_losses: 6,
            host_uploads: 12 * expected_step_uploads(&deferred)
                + 2 * one_time_codebook_uploads(variant),
            ..Counts::default()
        }
    );
    let read_loss = final_deferred_loss.ok_or("deferred loss absent")?.read()?;
    // Then: single final readback transfers 1 scalar loss matching eager loss and state bit-for-bit.
    assert_eq!(
        take(),
        Counts {
            scalar_losses: 1,
            ..Counts::default()
        }
    );
    assert_eq!(read_loss.to_bits(), final_eager_loss.to_bits());
    assert_eq!(dump_state(deferred.engine())?, dump_state(eager.engine())?);
    assert_eq!(
        dump_optimizer_state(&deferred)?,
        dump_optimizer_state(&eager)?
    );
    Ok(())
}

#[cfg(feature = "cpu")]
#[test]
fn should_gate_nonfinite_deferred_step_without_scalar_loss_readback() -> Result<(), Box<dyn Error>>
{
    // Given: a BF16 Hybrid MSE owner and an overflowing finite target that produces nonfinite loss.
    let mut deferred = owner(
        configuration(
            OptimizerVariant::HybridBlockwiseAdamW8Bit,
            "mean_squared_error",
        )?,
        Some("bf16"),
    )?;
    let shapes = step_shapes(&deferred)?;
    let freeze = selection(&deferred, &[])?;
    let input = vec![0.25_f32; usize::try_from(shapes.input.element_count())?];
    let overflow_target = vec![f32::MAX; usize::try_from(shapes.output.element_count())?];
    let target = graph_target(&shapes, &overflow_target, &[]);

    // When: a deferred resident training step evaluates the overflowing target.
    take();
    let forward = deferred.forward_resident(&shapes.input, &input, "nonfinite-deferred")?;
    let refused = deferred.prepare_resident_training_step_deferred(
        &forward,
        &target,
        "nonfinite-deferred",
        &freeze,
    );

    // Then: device finiteness gating refuses the step immediately with zero scalar loss readback.
    assert!(matches!(
        refused,
        Err(BurnTrainingError::OptimizerStep {
            source: crate::optimizer::OptimizerStepError::NonFiniteStepValue,
        })
    ));
    assert_eq!(
        take(),
        Counts {
            host_uploads: expected_step_uploads(&deferred)
                + one_time_codebook_uploads(OptimizerVariant::HybridBlockwiseAdamW8Bit),
            ..Counts::default()
        }
    );
    Ok(())
}
