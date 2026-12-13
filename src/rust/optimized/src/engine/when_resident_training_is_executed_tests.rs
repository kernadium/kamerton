//! Resident native sequence observations and first-refusal owner preservation.

use super::test_support::{Fixture, engine, initialization};
use super::{
    ComputeProfile, Engine, EngineError, LogicalTensor, Parameters, PreparedTrainingInput, Target,
};
use kamerton_configuration::{InitializationRecord, OptimizerVariant, ParameterShapePlan};
use kamerton_host_optimizer::{
    OptimizerFreezeSelection, OptimizerStateAndLedger, persistence_observation,
};
use kamerton_host_parameters::{
    ParameterGenerationId, ParameterRegistryEntry, parameter_entries_fingerprint_sha256,
};
use rstest::rstest;
use std::error::Error;

struct ResidentFixture {
    native: Engine,
    lineage: InitializationRecord,
    state: OptimizerStateAndLedger,
    freeze: OptimizerFreezeSelection,
    bound: PreparedTrainingInput,
}

impl ResidentFixture {
    fn generation(&self) -> &str {
        self.native.parameters.registry.generation_id()
    }

    fn update_count(&self) -> u64 {
        self.state.optimizer_state().cohort_ages().update_count()
    }
}

fn resident_fixture(
    profile: ComputeProfile,
    variant: OptimizerVariant,
) -> Result<ResidentFixture, Box<dyn Error>> {
    let mut fixture = Fixture::tiny(profile)?;
    fixture.variant = variant;
    let native = engine(fixture)?;
    let lineage = initialization(&native)?;
    let state = native.initialize_optimizer(&lineage)?;
    let plan = ParameterShapePlan::new(&native.model());
    let freeze = OptimizerFreezeSelection::new(&plan, &[])?;
    let bound = native.bind_training_input(vec![0.1; 4], 2)?;
    Ok(ResidentFixture {
        native,
        lineage,
        state,
        freeze,
        bound,
    })
}

#[rstest]
#[case::fp32_adamw(ComputeProfile::Binary32, OptimizerVariant::AdamW32)]
#[case::bf16_hybrid(ComputeProfile::BFloat16, OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_advance_resident_owners_without_state_codec_loop_when_native_sequence_executes(
    #[case] profile: ComputeProfile,
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: a current native engine, complete optimizer lineage, and one bound input reused across three steps.
    let mut resident = resident_fixture(profile, variant)?;
    let initial_generation = resident.generation().to_owned();
    let _ = persistence_observation::take();
    let _ = kamerton_host_parameters::persistence_observation::take();

    // When: each actual native step advances the same RAM owners without intermediate artifacts.
    let mut rows = Vec::new();
    for identity in ["step.0", "step.1", "step.2"] {
        let incoming = resident.generation().to_owned();
        resident.native.train_step_borrowed(
            &mut resident.state,
            &resident.bound,
            identity,
            Target::MeanSquaredError(&[0.0; 4]),
            &resident.freeze,
            &resident.lineage,
        )?;
        rows.push((incoming, resident.generation().to_owned()));
    }
    let optimizer_counts = persistence_observation::take();
    let parameter_counts = kamerton_host_parameters::persistence_observation::take();

    // Then: source-bound counters prove no state dump/load loop; exact generation chaining advances.
    assert_eq!(optimizer_counts, (0, 0));
    assert_eq!(parameter_counts, (0, 0));
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].0, initial_generation);
    assert!(rows.windows(2).all(|pair| pair[0].1 == pair[1].0));
    assert_eq!(rows[2].1, resident.generation());
    assert_eq!(resident.update_count(), 3);
    assert!(resident.native.forward_state().is_none());
    assert!(
        !resident
            .native
            .parameters
            .registry
            .has_computed_fingerprint()
    );
    let expected_fingerprint =
        parameter_entries_fingerprint_sha256(resident.native.parameters.registry.entries());
    let dumped = resident.native.parameters.dump()?;
    assert!(
        resident
            .native
            .parameters
            .registry
            .has_computed_fingerprint()
    );
    assert_eq!(
        dumped.artifact().parameter_fingerprint_sha256(),
        expected_fingerprint
    );
    Ok(())
}

#[test]
fn should_refuse_mutated_generation_matching_fingerprint_at_dump_when_deferred()
-> Result<(), Box<dyn Error>> {
    // Given: an initialized parameter generation and mutated candidate values.
    let initial = Parameters::initialize(Fixture::tiny(ComputeProfile::Binary32)?.model, 7)?;
    let plan = ParameterShapePlan::new(&initial.model);
    let mutated_values: Vec<Vec<f32>> = initial
        .registry
        .entries()
        .iter()
        .map(|entry| entry.values().iter().map(|value| value + 0.25).collect())
        .collect();
    let expected_entries: Vec<ParameterRegistryEntry> = mutated_values
        .iter()
        .enumerate()
        .map(|(index, values)| {
            ParameterRegistryEntry::new(plan.descriptor(index as u64)?, values.clone())
        })
        .collect::<Result<_, _>>()?;
    let colliding_generation =
        ParameterGenerationId::parse(parameter_entries_fingerprint_sha256(&expected_entries))?;

    // When: reusing the current generation is refused immediately, while a mutated candidate
    // whose generation collides with its canonical byte fingerprint defers hashing until dump.
    let reused = initial.next(
        initial.registry.generation_identity().clone(),
        mutated_values.clone(),
    );
    assert!(matches!(reused, Err(EngineError::Authority)));

    let colliding = initial.next(colliding_generation, mutated_values)?;
    assert!(!colliding.registry.has_computed_fingerprint());
    let dump_result = colliding.dump();

    // Then: external dump computes the canonical SHA-256 and refuses the colliding generation.
    assert!(colliding.registry.has_computed_fingerprint());
    assert!(matches!(dump_result, Err(EngineError::Authority)));
    Ok(())
}

#[rstest]
#[case::one_dimensional_column_split(1, 600)]
#[case::row_split(32, 256)]
#[case::two_dimensional_tile_split(4, 1024)]
fn should_match_serial_bfloat16_rounding_across_tile_plans_and_refuse_nonfinite(
    #[case] rows: usize,
    #[case] columns: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: deterministic finite values covering 1D, row-split, and 2D tile plans on 16 workers.
    let execution = crate::runner::portable_execution(16, 1)?;
    let element_count = rows * columns;
    let values: Vec<f32> = (0..element_count)
        .map(|index| ((index % 193) as f32 - 96.0) * 0.125 + 0.003_906_25)
        .collect();

    // When: the row-partitioned owned store and the tiled borrowed store round the same inputs.
    let serial = LogicalTensor::store(values.clone(), rows, columns, ComputeProfile::BFloat16)?;
    let owned = LogicalTensor::store_with_execution(
        values.clone(),
        rows,
        columns,
        ComputeProfile::BFloat16,
        false,
        &execution,
    )?;
    let parallel = LogicalTensor::store_slice_with_execution(
        &values,
        rows,
        columns,
        ComputeProfile::BFloat16,
        &execution,
    )?;

    // Then: both match the serial bytes and both reject a NaN in the last element.
    let expected = serial.record("weight")?;
    assert_eq!(owned.record("weight")?, expected);
    assert_eq!(parallel.record("weight")?, expected);
    let mut nonfinite_values = values;
    let planted_index = element_count - 1;
    nonfinite_values[planted_index] = f32::NAN;
    let refused = LogicalTensor::store_slice_with_execution(
        &nonfinite_values,
        rows,
        columns,
        ComputeProfile::BFloat16,
        &execution,
    );
    assert!(matches!(refused, Err(EngineError::NonFinite)));
    let refused_owned = LogicalTensor::store_with_execution(
        nonfinite_values,
        rows,
        columns,
        ComputeProfile::BFloat16,
        false,
        &execution,
    );
    assert!(matches!(refused_owned, Err(EngineError::NonFinite)));
    Ok(())
}

#[test]
fn should_adopt_the_original_allocation_and_reject_unchecked_nonfinite_when_storing_owned_fp32()
-> Result<(), Box<dyn Error>> {
    // Given: finite weights in two independent allocations, plus an unchecked infinity.
    let execution = crate::runner::portable_execution(2, 1)?;
    let serial_input = vec![1.25, -3.0];
    let parallel_input = serial_input.clone();
    let serial_address = serial_input.as_ptr() as usize;
    let parallel_address = parallel_input.as_ptr() as usize;
    let profile = ComputeProfile::Binary32;

    // When: each entry point takes ownership of its input vector.
    let serial = LogicalTensor::store(serial_input, 1, 2, profile)?;
    let parallel =
        LogicalTensor::store_with_execution(parallel_input, 1, 2, profile, false, &execution)?;

    // Then: neither copies FP32 weights, and neither admits unchecked nonfinite input.
    assert_eq!(serial.backing_store(), serial_address);
    assert_eq!(parallel.backing_store(), parallel_address);
    assert!(matches!(
        LogicalTensor::store(vec![f32::INFINITY], 1, 1, profile),
        Err(EngineError::NonFinite)
    ));
    let refused =
        LogicalTensor::store_with_execution(vec![f32::INFINITY], 1, 1, profile, false, &execution);
    assert!(matches!(refused, Err(EngineError::NonFinite)));
    Ok(())
}

#[test]
fn should_preserve_the_successful_prefix_and_stop_later_work_when_a_native_step_refuses()
-> Result<(), Box<dyn Error>> {
    use crate::runner::execute_native_stop_sequence;
    use kamerton_host_runner::operation_error::OperationFailureClass;

    // Given: one valid step, one numerical refusal, and a third step that must never execute.
    let mut direct = resident_fixture(ComputeProfile::Binary32, OptimizerVariant::AdamW32)?;
    direct.native.train_step_borrowed(
        &mut direct.state,
        &direct.bound,
        "step.0",
        Target::MeanSquaredError(&[0.0_f32; 4]),
        &direct.freeze,
        &direct.lineage,
    )?;
    let first_generation = direct.generation().to_owned();
    let direct_refusal = direct.native.train_step_borrowed(
        &mut direct.state,
        &direct.bound,
        "step.1",
        Target::MeanSquaredError(&[f32::NAN; 4]),
        &direct.freeze,
        &direct.lineage,
    );

    // And: the production multi-step PreparedTrain owner over the identical three-step sequence.
    let production = resident_fixture(ComputeProfile::Binary32, OptimizerVariant::AdamW32)?;
    let inputs = vec![
        production.bound,
        production.native.bind_training_input(vec![0.1; 4], 2)?,
        production.native.bind_training_input(vec![0.1; 4], 2)?,
    ];

    // When: production PreparedTrain::run executes step 0 and hits NonFinite on step 1 inside the
    // multi-step prefix [step 1, step 2], without any test-side loop break.
    let outcome = execute_native_stop_sequence(
        production.native,
        production.state,
        production.lineage,
        production.freeze,
        inputs,
        vec![vec![0.0_f32; 4], vec![f32::NAN; 4], vec![0.0_f32; 4]],
    )
    .map_err(|failure| failure.message)?;

    // Then: direct step refusal preserves the exact first successful generation and update count,
    // and production PreparedTrain stops before step 2 and retires the owner against later work.
    assert!(matches!(
        direct_refusal,
        Err(crate::runner::CompositionError::Graph(
            EngineError::NonFinite
        ))
    ));
    assert_eq!(first_generation, direct.generation());
    assert_eq!(direct.update_count(), 1);
    assert_eq!(outcome.prefix_completed, 1);
    assert!(matches!(
        outcome.run_refusal.class,
        OperationFailureClass::NonFinite
    ));
    assert_eq!(
        outcome.later_run_refusal.message,
        "prepared training owner is retired"
    );
    assert_eq!(
        outcome.finish_refusal.message,
        "prepared training owner is retired"
    );
    Ok(())
}
