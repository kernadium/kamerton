//! The freshness generation and the content fingerprint stay separate through capture,
//! checkpoints, optimizer steps and gradient-snapshot adoption.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use kamerton_configuration::{OptimizerConfiguration, OptimizerVariant};
use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack, tensorpack_sha256};

use super::gradient_registry::CubeClGradientRegistry;
use super::state::decode_parameter_tensorpack;
use super::test_support::{
    configuration, constant_engine, create_optimizer_state, next_generation,
};
use super::{
    CubeClEngineStateError, CubeClGraphBackwardResult, CubeClGraphTarget,
    CubeClParameterInitializationError, InitializedCubeClEngine, adopt_gradient_snapshot, backward,
    capture_training_parameters, dump_state, forward, load_state,
};
use crate::apply_step;
use crate::optimizer::{OptimizerFreezeSelection, OptimizerStepError};

#[test]
fn should_keep_the_fingerprint_beside_an_adopted_generation_when_training_parameters_are_captured()
-> Result<(), Box<dyn Error>> {
    // Given: one initial checkpoint and a later generation authenticated for the same bytes.
    let configuration = configuration(1, 2, 3, 1, 2, true)?;
    let dump = dump_state(&constant_engine(&configuration, 0.25, -0.5)?)?;
    let adopted = next_generation("adopted-later-generation")?;

    // When: the bytes are captured under that generation and checkpointed again.
    let engine = capture_training_parameters(
        &cubecl::Device::Cpu(CpuDevice),
        &configuration,
        (
            dump.bytes(),
            dump.artifact().byte_count(),
            dump.artifact().sha256(),
        ),
        adopted.clone(),
    )?;
    let redump = dump_state(&engine)?;

    // Then: the generation is the adopted one and the fingerprint is still the content digest.
    assert_eq!(engine.parameter_generation_id(), &adopted);
    assert_eq!(
        engine.parameter_fingerprint(),
        Some(dump.artifact().parameter_fingerprint())
    );
    assert_eq!(redump.artifact().parameter_generation_id(), &adopted);
    assert_eq!(redump.bytes(), dump.bytes());
    Ok(())
}

#[test]
fn should_adopt_the_saved_generation_when_a_trained_checkpoint_is_loaded()
-> Result<(), Box<dyn Error>> {
    // Given: a checkpoint whose saved generation differs from its content fingerprint.
    let configuration = configuration(1, 2, 3, 1, 2, true)?;
    let initial = dump_state(&constant_engine(&configuration, 0.25, -0.5)?)?;
    let trained = capture_training_parameters(
        &cubecl::Device::Cpu(CpuDevice),
        &configuration,
        (
            initial.bytes(),
            initial.artifact().byte_count(),
            initial.artifact().sha256(),
        ),
        next_generation("trained-generation")?,
    )?;
    let checkpoint = dump_state(&trained)?;
    let mut engine = constant_engine(&configuration, -0.125, 0.5)?;

    // When: another engine loads that checkpoint.
    load_state(&mut engine, checkpoint.bytes(), checkpoint.artifact())?;

    // Then: it adopts the saved generation unchanged and recomputes the same fingerprint.
    assert_eq!(
        engine.parameter_generation_id(),
        checkpoint.artifact().parameter_generation_id()
    );
    assert_ne!(
        Some(engine.parameter_generation_id()),
        engine.parameter_fingerprint()
    );
    assert_eq!(
        engine.parameter_fingerprint(),
        Some(checkpoint.artifact().parameter_fingerprint())
    );
    Ok(())
}

#[test]
fn should_refuse_a_step_when_the_next_generation_is_not_fresh() -> Result<(), Box<dyn Error>> {
    // Given: a valid gradient generation and optimizer state for one engine.
    let (engine, reverse) = gradients_for(0.125, "stale-next")?;
    let optimizer =
        OptimizerConfiguration::new(OptimizerVariant::AdamW32, 0.01, 0.9, 0.999, 1.0e-8, 0.1)?;
    let state = create_optimizer_state(&engine, &optimizer)?;
    let freeze = OptimizerFreezeSelection::new(&engine.model_configuration(), &[])?;

    // When: the step is offered the source generation as its next generation.
    let observed = apply_step(
        &engine,
        &optimizer,
        (reverse.gradient_registry(), &state),
        &freeze,
        &engine.parameter_generation_id().clone(),
    );

    // Then: no candidate is built, because a transaction must mint a fresh generation.
    assert!(matches!(
        observed,
        Err(OptimizerStepError::ParameterGenerationMismatch)
    ));
    Ok(())
}

#[test]
fn should_upload_identical_gradients_when_a_backward_snapshot_is_adopted()
-> Result<(), Box<dyn Error>> {
    // Given: one backward gradient generation serialized as its snapshot TensorPack.
    let (engine, reverse) = gradients_for(0.125, "adopted-snapshot")?;
    let bytes = snapshot_bytes(&reverse, None)?;

    // When: the snapshot is adopted as a gradient generation for the same engine.
    let adopted = adopt_gradient_snapshot(
        &engine,
        (
            &bytes,
            u64::try_from(bytes.len())?,
            &tensorpack_sha256(&bytes),
        ),
    )?;

    // Then: every gradient is bit-identical and bound to the engine's generation.
    let original = reverse.gradient_registry();
    assert_eq!(adopted.len(), original.len());
    for (left, right) in adopted.entries().iter().zip(original.entries()) {
        assert_eq!(left.canonical_name(), right.canonical_name());
        assert_eq!(bits(left.values()), bits(right.values()));
    }
    assert_eq!(
        adopted.source_parameter_generation_id(),
        engine.parameter_generation_id().as_str()
    );
    Ok(())
}

#[test]
fn should_refuse_a_gradient_snapshot_when_its_inventory_or_values_differ()
-> Result<(), Box<dyn Error>> {
    // Given: snapshots with one record missing and with one nonfinite gradient.
    let (engine, reverse) = gradients_for(0.125, "refused-snapshot")?;
    let missing = snapshot_bytes(&reverse, Some(Edit::DropFirst))?;
    let nonfinite = snapshot_bytes(&reverse, Some(Edit::NonFiniteFirst))?;

    // When: each is offered for adoption.
    let observed = [&missing, &nonfinite].map(|bytes| {
        adopt_gradient_snapshot(
            &engine,
            (bytes, bytes.len() as u64, &tensorpack_sha256(bytes)),
        )
        .err()
    });

    // Then: nothing is substituted: the inventory and the finite-value refusals stand.
    assert_eq!(
        observed,
        [
            Some(CubeClEngineStateError::ParameterInventoryMismatch),
            Some(CubeClEngineStateError::ParameterMaterialization(
                CubeClParameterInitializationError::NonFiniteValue
            )),
        ]
    );
    Ok(())
}

#[test]
fn should_refuse_host_gradients_when_their_count_or_order_differs_from_the_registry()
-> Result<(), Box<dyn Error>> {
    // Given: one decoded gradient snapshot, a copy missing its last gradient and a copy with
    // its first two gradients swapped.
    let (engine, reverse) = gradients_for(0.125, "host-gradients")?;
    let bytes = snapshot_bytes(&reverse, None)?;
    let (count, sha256) = (u64::try_from(bytes.len())?, tensorpack_sha256(&bytes));
    let decode =
        || decode_parameter_tensorpack(&engine.model_configuration, (&bytes, count, &sha256));
    let mut short = decode()?;
    short.pop();
    let mut swapped = decode()?;
    swapped.swap(0, 1);

    // When: each is uploaded as the engine's gradient registry.
    let observed = [short, swapped].map(|gradients| {
        CubeClGradientRegistry::from_host(&engine.client, &engine.parameter_registry, gradients)
            .err()
    });

    // Then: both are refused as a plan mismatch, never truncated or assigned to other names.
    assert_eq!(
        observed,
        [
            Some(CubeClParameterInitializationError::PlanMismatch),
            Some(CubeClParameterInitializationError::PlanMismatch),
        ]
    );
    Ok(())
}

#[derive(Clone, Copy)]
enum Edit {
    DropFirst,
    NonFiniteFirst,
}

fn gradients_for(
    value: f32,
    batch: &str,
) -> Result<(InitializedCubeClEngine, CubeClGraphBackwardResult), Box<dyn Error>> {
    let configuration = configuration(1, 2, 3, 1, 2, true)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = constant_engine(&configuration, value, 0.5)?;
    let shape = TensorShape::new(&[1, 1])?;
    let prediction = forward(&mut engine, workload, &shape, &[0.75], batch)?;
    let target_shape = TensorShape::new(&[1, 2])?;
    let reverse = backward(
        &mut engine,
        &prediction,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &target_shape,
            values: &[-0.5, 0.25],
        },
        batch,
    )?;
    Ok((engine, reverse))
}

fn snapshot_bytes(
    reverse: &CubeClGraphBackwardResult,
    edit: Option<Edit>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut records = Vec::new();
    for (index, entry) in reverse.gradient_registry().entries().iter().enumerate() {
        let mut values = entry.values().to_vec();
        match edit {
            Some(Edit::DropFirst) if index == 0 => continue,
            Some(Edit::NonFiniteFirst) if index == 0 => values[0] = f32::INFINITY,
            _ => {}
        }
        records.push(TensorRecord::new(
            TensorName::parse(entry.canonical_name())?,
            ElementDataType::Binary32,
            entry.shape().dimensions().to_vec(),
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )?);
    }
    Ok(encode_tensorpack(records)?)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}
