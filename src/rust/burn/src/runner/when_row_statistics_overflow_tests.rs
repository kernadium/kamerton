//! A resident training step on a finite row whose squares overflow. Its zeros give a finite loss
//! and finite gradients, so only the statistics of the row can stop the update.

use std::error::Error;

use kamerton_configuration::{LossIdentity, OptimizerVariant};
use kamerton_contracts::v1::TensorShape;
use rstest::rstest;

use super::{BurnTrainingError, BurnTrainingState, dump_optimizer_state};
use crate::engine::{BurnGraphTarget, dump_state};
use crate::optimizer::{OptimizerFreezeSelection, OptimizerStepError};

/// 2^100 is finite in BF16 and in FP32, and its square is above the largest value of both.
const LARGE: f32 = 1.267_650_6e30;
const ORDINARY_INPUT: [f32; 4] = [0.25, -0.5, 0.75, 1.0];
const LARGE_INPUT: [f32; 4] = [0.25, -0.5, LARGE, LARGE];

type StateFixture = fn(LossIdentity) -> Result<BurnTrainingState, Box<dyn Error>>;

#[cfg(feature = "cpu")]
fn cpu_bf16(loss: LossIdentity) -> Result<BurnTrainingState, Box<dyn Error>> {
    cpu_state("bf16", loss)
}

#[cfg(feature = "cpu")]
fn cpu_fp32(loss: LossIdentity) -> Result<BurnTrainingState, Box<dyn Error>> {
    cpu_state("fp32", loss)
}

#[cfg(feature = "cpu")]
fn cpu_state(dtype: &str, loss: LossIdentity) -> Result<BurnTrainingState, Box<dyn Error>> {
    let configuration = crate::test_support::with_execution(
        crate::test_support::training_configuration_with_loss(OptimizerVariant::AdamW32, loss)?,
        &crate::engine::when_cpu_graph_is_executed_tests::execution(dtype),
    )?;
    let engine = crate::engine::initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;
    crate::test_support::training_state(configuration, engine)
}

#[cfg(feature = "rocm")]
fn rocm_bf16(loss: LossIdentity) -> Result<BurnTrainingState, Box<dyn Error>> {
    let configuration =
        crate::test_support::training_configuration_with_loss(OptimizerVariant::AdamW32, loss)?;
    let engine = crate::engine::initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    crate::test_support::training_state(configuration, engine)
}

/// When a resident step hands its loss to the host.
#[derive(Clone, Copy, Debug)]
enum LossReadback {
    WithTheStep,
    Deferred,
}

/// Runs one resident step on the input and adopts it, or returns the refusal of its preparation.
fn train(
    state: &mut BurnTrainingState,
    input: &[f32],
    batch_identity: &str,
    readback: LossReadback,
) -> Result<(), Box<dyn Error>> {
    let shape = TensorShape::new(&[2, 2])?;
    let classes = TensorShape::new(&[2])?;
    let workload = *state
        .configuration()
        .workload_configuration()
        .ok_or("workload absent")?;
    let target = match workload.loss_identity().ok_or("loss absent")? {
        LossIdentity::MeanSquaredError => BurnGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.5, -0.25, 0.25, 0.0],
        },
        LossIdentity::SoftmaxCrossEntropy => BurnGraphTarget::SoftmaxCrossEntropy {
            shape: &classes,
            class_index: &[1, 0],
        },
    };
    let freeze = OptimizerFreezeSelection::new(
        state.configuration().model_configuration(),
        &[],
        &"a".repeat(64),
    )?;
    let forward = state.forward_resident(&shape, input, batch_identity)?;
    match readback {
        LossReadback::WithTheStep => {
            let candidate =
                state.prepare_resident_training_step(&forward, &target, batch_identity, &freeze)?;
            state.adopt_training_step(candidate)?;
        }
        LossReadback::Deferred => {
            let candidate = state.prepare_resident_training_step_deferred(
                &forward,
                &target,
                batch_identity,
                &freeze,
            )?;
            state.adopt_deferred_training_step(candidate)?;
        }
    }
    Ok(())
}

#[rstest]
#[cfg_attr(feature = "cpu", case::cpu_bf16(cpu_bf16))]
#[cfg_attr(feature = "cpu", case::cpu_fp32(cpu_fp32))]
#[cfg_attr(feature = "rocm", case::rocm_bf16(rocm_bf16))]
fn should_refuse_the_update_and_continue_unchanged_when_the_squares_of_a_row_overflow(
    #[case] fixture: StateFixture,
    #[values(LossIdentity::MeanSquaredError, LossIdentity::SoftmaxCrossEntropy)] loss: LossIdentity,
    #[values(LossReadback::WithTheStep, LossReadback::Deferred)] readback: LossReadback,
) -> Result<(), Box<dyn Error>> {
    // Given: two equal training states after one ordinary step.
    let mut state = fixture(loss)?;
    let mut undisturbed = fixture(loss)?;
    train(&mut state, &ORDINARY_INPUT, "first", readback)?;
    train(&mut undisturbed, &ORDINARY_INPUT, "first", readback)?;

    // When: one of them meets a batch with a finite row whose squares overflow.
    let observed = train(&mut state, &LARGE_INPUT, "large-row", readback);

    // Then: the update is refused as nonfinite. Parameters, optimizer state and update count are
    // the ones from before, and the next step equals that of the state that never met the row.
    let refusal = observed.err().ok_or("the update was accepted")?;
    assert!(
        matches!(
            refusal.downcast_ref::<BurnTrainingError>(),
            Some(BurnTrainingError::OptimizerStep {
                source: OptimizerStepError::NonFiniteStepValue
            })
        ),
        "{refusal}"
    );
    assert_same_state(&state, &undisturbed, 1)?;
    train(&mut state, &ORDINARY_INPUT, "second", readback)?;
    train(&mut undisturbed, &ORDINARY_INPUT, "second", readback)?;
    assert_same_state(&state, &undisturbed, 2)
}

fn assert_same_state(
    state: &BurnTrainingState,
    undisturbed: &BurnTrainingState,
    update_count: u64,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        dump_state(state.engine())?,
        dump_state(undisturbed.engine())?
    );
    assert_eq!(
        dump_optimizer_state(state)?,
        dump_optimizer_state(undisturbed)?
    );
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        update_count
    );
    Ok(())
}
