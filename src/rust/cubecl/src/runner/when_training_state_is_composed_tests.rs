//! Atomic rust_cubecl runner-composition tests over the existing engine and optimizer candidates.

use std::error::Error;

use crate::engine::test_support::next_generation;

use cubecl::cpu::CpuDevice;
use cubecl::prelude::CubeElement;
use kamerton_configuration::{AdmittedConfiguration, OptimizerVariant, ParameterShapePlan};
use kamerton_contracts::v1::TensorShape;

use super::{CubeClTrainingAdoptionError, CubeClTrainingState};
use crate::engine::optimizer_reset_test_support::{
    ACTION_SHA256, DeterministicMaterialProvider, POLICY_SHA256, ProviderFault, nonfresh_fixture,
    reset_configuration,
};
use crate::engine::{CubeClGraphBackwardResult, CubeClGraphTarget, initialize};
use crate::optimizer::{
    OptimizerFreezeSelection, OptimizerResetCoordinate, OptimizerResetError,
    load_state as load_optimizer_state,
};
use crate::{CubeClOptimizerAllocationPort, CubeClOptimizerState};

#[derive(Clone, Copy)]
struct CycleCase {
    width: i32,
    intermediate_width: i32,
    variant: OptimizerVariant,
    coordinates: &'static [OptimizerResetCoordinate],
    expected_ledger_sha256: &'static str,
}

const ADAM_COORDINATES: &[OptimizerResetCoordinate] = &[OptimizerResetCoordinate::new(0, 1)];
const Q8_COORDINATES: &[OptimizerResetCoordinate] = &[
    OptimizerResetCoordinate::new(0, 0),
    OptimizerResetCoordinate::new(0, 1),
];
const CYCLE_CASES: [CycleCase; 2] = [
    CycleCase {
        width: 2,
        intermediate_width: 3,
        variant: OptimizerVariant::AdamW32,
        coordinates: ADAM_COORDINATES,
        expected_ledger_sha256: "6a8101c76267602db1e153246db19d6506a148f50444bb4f3059311f18040ec7",
    },
    CycleCase {
        width: 64,
        intermediate_width: 64,
        variant: OptimizerVariant::HybridBlockwiseAdamW8Bit,
        coordinates: Q8_COORDINATES,
        expected_ledger_sha256: "4293010b17ab40c03cf52f34ed67bb661567e2016c45b18450ed6d7e07eb2ed7",
    },
];

#[test]
fn should_complete_train_reset_train_when_cpu_owns_each_optimizer_variant()
-> Result<(), Box<dyn Error>> {
    // Given: one complete CPU case for each resident optimizer state representation.

    // When: the runner completes train, reset, then train for both cases.
    for case in CYCLE_CASES {
        exercise_cycle(&cubecl::Device::Cpu(CpuDevice), case)?;
    }

    // Then: the shared exercise authenticated both exact state variants and their reset evidence.
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
fn should_complete_train_reset_train_when_hip_owns_each_optimizer_variant()
-> Result<(), Box<dyn Error>> {
    use cubecl::hip::AmdDevice;

    // Given: the same complete cases on the physical HIP route.

    // When: the runner completes both train-reset-train cycles.
    for case in CYCLE_CASES {
        exercise_cycle(&cubecl::Device::Hip(AmdDevice::default()), case)?;
    }

    // Then: HIP retained the same exact host-authenticated ledger evidence and state lifecycle.
    Ok(())
}

#[test]
fn should_reject_stale_reset_when_all_frozen_step_keeps_parameter_identity()
-> Result<(), Box<dyn Error>> {
    // Given: reset and all-frozen step candidates share one live epoch and parameter identity.
    let mut state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let reverse = evaluate_gradients(&mut state, 2, "stale-source")?;
    let provider = material_provider(&state);
    let reset = state.prepare_optimizer_reset(
        ADAM_COORDINATES,
        (ACTION_SHA256, Some(POLICY_SHA256)),
        &provider,
        &next_generation("reset-next")?,
    )?;
    let all_ordinals =
        (0..state.optimizer_state().cohort_ages().cohort_count()).collect::<Vec<_>>();
    let freeze =
        OptimizerFreezeSelection::new(state.configuration().model_configuration(), &all_ordinals)?;
    let next = next_generation("when_training_state_is_composed_tests:1")?;
    let step = state.prepare_optimizer_step(reverse.gradient_registry(), &freeze, &next)?;
    let unchanged_fingerprint = crate::dump_state(state.engine())?
        .artifact()
        .parameter_fingerprint()
        .clone();
    assert!(step.parameter_registry().parameter_fingerprint().is_none());

    // When: the step advances the opaque runner epoch, then stale reset adoption is attempted.
    state.adopt_optimizer_step(step)?;
    let input_shape = TensorShape::new(&[1, 2])?;
    let cached = state.forward(&input_shape, &[0.25, -0.5], "stale-preserved")?;
    let ledger_sha256 = state.generation_ledger_sha256().to_owned();
    let observed = state.adopt_optimizer_reset(reset);

    // Then: equal parameter content does not bypass the epoch join and every live owner, under
    // the step's supplied generation, is retained.
    assert_eq!(observed, Err(CubeClTrainingAdoptionError::StaleCandidate));
    assert_eq!(state.engine().parameter_generation_id(), &next);
    assert_eq!(
        crate::dump_state(state.engine())?
            .artifact()
            .parameter_fingerprint(),
        &unchanged_fingerprint
    );
    assert_eq!(read_update_count(&state)?, 74);
    assert_eq!(state.generation_ledger_sha256(), ledger_sha256);
    assert!(state.last_reset_publication().is_none());
    assert_eq!(
        state.activation_cache().map(|cache| cache.batch_identity()),
        Some("stale-preserved")
    );
    let target_shape = TensorShape::new(&[1, 2])?;
    let target = [0.0_f32; 2];
    state.backward(
        &cached,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &target_shape,
            values: &target,
        },
        "stale-preserved",
    )?;
    Ok(())
}

#[test]
fn should_retain_live_state_and_cache_when_reset_material_is_refused() -> Result<(), Box<dyn Error>>
{
    // Given: one live cache and a provider that forges its first material digest.
    let mut state = training_state(
        &cubecl::Device::Cpu(CpuDevice),
        2,
        3,
        OptimizerVariant::AdamW32,
    )?;
    let input_shape = TensorShape::new(&[1, 2])?;
    let cached = state.forward(&input_shape, &[0.25, -0.5], "refusal-preserved")?;
    let provider = DeterministicMaterialProvider::new(
        ParameterShapePlan::new(state.configuration().model_configuration()),
        ProviderFault::WrongDigest,
    );
    let generation = state.engine().parameter_generation_id().as_str().to_owned();
    let ledger_sha256 = state.generation_ledger_sha256().to_owned();
    let update_count = read_update_count(&state)?;

    // When: reset preparation rejects the forged payload before a candidate can be adopted.
    let observed = state.prepare_optimizer_reset(
        ADAM_COORDINATES,
        (ACTION_SHA256, Some(POLICY_SHA256)),
        &provider,
        &next_generation("reset-next")?,
    );

    // Then: no owner changes and the exact pre-existing forward authority remains consumable.
    assert!(matches!(
        observed,
        Err(CubeClTrainingAdoptionError::OptimizerReset(
            OptimizerResetError::InvalidMaterial("tensor binding")
        ))
    ));
    assert_eq!(provider.calls(), 1);
    assert_eq!(
        state.engine().parameter_generation_id().as_str(),
        generation
    );
    assert_eq!(state.generation_ledger_sha256(), ledger_sha256);
    assert_eq!(read_update_count(&state)?, update_count);
    assert_eq!(
        state.activation_cache().map(|cache| cache.batch_identity()),
        Some("refusal-preserved")
    );
    let target_shape = TensorShape::new(&[1, 2])?;
    let target = [0.0_f32; 2];
    state.backward(
        &cached,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &target_shape,
            values: &target,
        },
        "refusal-preserved",
    )?;
    Ok(())
}

fn exercise_cycle(device: &cubecl::Device, case: CycleCase) -> Result<(), Box<dyn Error>> {
    let mut state = training_state(device, case.width, case.intermediate_width, case.variant)?;
    assert_eq!(read_update_count(&state)?, 73);
    let first_reverse = evaluate_gradients(&mut state, case.width, "cycle-first-train")?;
    let freeze = OptimizerFreezeSelection::new(state.configuration().model_configuration(), &[])?;
    let first_step = state.prepare_optimizer_step(
        first_reverse.gradient_registry(),
        &freeze,
        &next_generation("when_training_state_is_composed_tests:2")?,
    )?;
    let input_shape = TensorShape::new(&[1, u64::try_from(case.width)?])?;
    let input = input_values(case.width)?;
    state.forward(&input_shape, &input, "step-cache-invalidated")?;
    state.adopt_optimizer_step(first_step)?;
    assert!(state.activation_cache().is_none());
    assert_eq!(read_update_count(&state)?, 74);

    let provider = material_provider(&state);
    let reset = state.prepare_optimizer_reset(
        case.coordinates,
        (ACTION_SHA256, Some(POLICY_SHA256)),
        &provider,
        &next_generation("reset-next")?,
    )?;
    state.forward(&input_shape, &input, "reset-cache-invalidated")?;
    state.adopt_optimizer_reset(reset)?;
    assert!(state.activation_cache().is_none());
    assert_eq!(
        state.optimizer_state().source_state_configuration_sha256(),
        Some(state.configuration().configuration_sha256())
    );
    assert_eq!(provider.calls(), 1);
    assert_eq!(read_update_count(&state)?, 74);
    assert_eq!(
        state.generation_ledger_sha256(),
        case.expected_ledger_sha256
    );
    let publication = state.last_reset_publication().ok_or("reset publication")?;
    assert_eq!(
        publication.generation_ledger_sha256(),
        case.expected_ledger_sha256
    );
    assert_eq!(publication.event().action_identity_sha256(), ACTION_SHA256);
    assert_eq!(
        publication.event().policy_identity_sha256(),
        Some(POLICY_SHA256)
    );

    let second_reverse = evaluate_gradients(&mut state, case.width, "cycle-second-train")?;
    let second_step = state.prepare_optimizer_step(
        second_reverse.gradient_registry(),
        &freeze,
        &next_generation("when_training_state_is_composed_tests:3")?,
    )?;
    state.adopt_optimizer_step(second_step)?;
    assert_eq!(read_update_count(&state)?, 75);
    assert_eq!(
        state.optimizer_state().parameter_generation_id(),
        state.engine().parameter_generation_id().as_str()
    );
    Ok(())
}

pub(crate) fn training_state(
    device: &cubecl::Device,
    width: i32,
    intermediate_width: i32,
    variant: OptimizerVariant,
) -> Result<CubeClTrainingState, Box<dyn Error>> {
    let configuration = reset_configuration(width, intermediate_width, variant)?;
    training_from_configuration(device, configuration)
}

pub(crate) fn training_from_configuration(
    device: &cubecl::Device,
    configuration: AdmittedConfiguration,
) -> Result<CubeClTrainingState, Box<dyn Error>> {
    let engine = initialize(
        device,
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let fixture = nonfresh_fixture(&configuration, engine.parameter_generation_id().as_str())?;
    let (optimizer_state, ledger) = load_fixture_state(&configuration, &engine, &fixture)?;
    let initialization_record = crate::engine::test_support::initialization_record(
        &configuration,
        engine.parameter_generation_id().as_str(),
    )?;
    Ok(CubeClTrainingState::new(
        configuration,
        initialization_record,
        engine,
        optimizer_state,
        ledger,
    )?)
}

fn load_fixture_state(
    configuration: &AdmittedConfiguration,
    engine: &crate::InitializedCubeClEngine,
    fixture: &crate::optimizer::load_test_support::OptimizerStateLoadFixture,
) -> Result<
    (
        CubeClOptimizerState,
        crate::optimizer::OptimizerNeuronResetGenerationLedger,
    ),
    Box<dyn Error>,
> {
    let port = CubeClOptimizerAllocationPort::new(engine);
    Ok(load_optimizer_state(
        configuration,
        engine.parameter_registry(),
        fixture.artifacts()?,
        &port,
    )?
    .into_parts())
}

fn evaluate_gradients(
    state: &mut CubeClTrainingState,
    width: i32,
    batch_identity: &str,
) -> Result<CubeClGraphBackwardResult, Box<dyn Error>> {
    let shape = TensorShape::new(&[1, u64::try_from(width)?])?;
    let input = input_values(width)?;
    let prediction = state.forward(&shape, &input, batch_identity)?;
    let target = vec![0.0_f32; usize::try_from(width)?];
    Ok(state.backward(
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &target,
        },
        batch_identity,
    )?)
}

fn input_values(width: i32) -> Result<Vec<f32>, Box<dyn Error>> {
    let count = usize::try_from(width)?;
    Ok((0..count)
        .map(|index| (index as f32 - count as f32 / 2.0) / 256.0)
        .collect())
}

pub(super) fn material_provider(state: &CubeClTrainingState) -> DeterministicMaterialProvider {
    DeterministicMaterialProvider::new(
        ParameterShapePlan::new(state.configuration().model_configuration()),
        ProviderFault::None,
    )
}

fn read_update_count(state: &CubeClTrainingState) -> Result<u64, Box<dyn Error>> {
    let tensor = state
        .optimizer_state()
        .cohort_ages()
        .update_count()
        .allocation()
        .tensor();
    let bytes = state.engine().client().read_one(tensor.handle.clone())?;
    Ok(*u64::from_bytes(&bytes).first().ok_or("update count")?)
}
