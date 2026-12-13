// source-exception: rules=SOURCE_MODULE_SIZE; reason=one cohesive parallel-step parity and inline-validation test suite sharing fixtures; owner=rust-optimized
//! Bitwise equivalence, multi-worker/geometry coverage, and planted refusal proofs for parallel steps.

use std::cell::Cell;
use std::error::Error;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::configuration::{OptimizerConfiguration, OptimizerVariant, ParameterShapePlan};
use crate::reset_test_support::{GENERATION_ONE, GENERATION_ZERO, OwnedParameterSource};
use crate::step_test_support::{
    OwnedGradientSource, StepTransaction, TransactionFault, clone_entries,
};
use crate::test_support::model_configuration;
use crate::{
    OptimizerFreezeSelection, OptimizerMomentKind, OptimizerMomentStorage,
    OptimizerMomentStorageKind, OptimizerParameterMomentState, OptimizerParameterSource,
    OptimizerState, OptimizerStateCodecError, OptimizerStepError, OptimizerStepRequest,
    ParallelOptimizerStepInputs, UpdateCohortAgeState, apply_step, apply_step_parallel,
    create_state,
};
use rstest::rstest;

struct Geometry {
    input_width: i32,
    model_width: i32,
    intermediate_width: i32,
    block_count: i32,
    output_width: i32,
    output_bias: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExpectedDispatch {
    Inline,
    Parallel,
}

const SMALL_GEOMETRY: Geometry = Geometry {
    input_width: 4,
    model_width: 4,
    intermediate_width: 6,
    block_count: 1,
    output_width: 3,
    output_bias: false,
};

const ODD_TAIL_GEOMETRY: Geometry = Geometry {
    input_width: 29,
    model_width: 29,
    intermediate_width: 149,
    block_count: 2,
    output_width: 17,
    output_bias: true,
};

const WIDE_MULTI_BLOCK_GEOMETRY: Geometry = Geometry {
    input_width: 64,
    model_width: 64,
    intermediate_width: 128,
    block_count: 2,
    output_width: 32,
    output_bias: true,
};

struct ParallelStepFixture {
    plan: ParameterShapePlan,
    configuration: OptimizerConfiguration,
    parameters: Vec<Vec<f32>>,
    gradients: Vec<Vec<f32>>,
    parameter_source: OwnedParameterSource,
    gradient_source: OwnedGradientSource,
}

fn build_fixture(
    variant: OptimizerVariant,
    geometry: &Geometry,
) -> Result<ParallelStepFixture, Box<dyn Error>> {
    let model = model_configuration(
        geometry.input_width,
        geometry.model_width,
        geometry.intermediate_width,
        geometry.block_count,
        geometry.output_width,
        geometry.output_bias,
    )?;
    let plan = ParameterShapePlan::new(&model);
    let configuration = OptimizerConfiguration::new(variant, 0.001, 0.9, 0.999, 1.0e-8, 0.01)?;
    let mut parameter_source = OwnedParameterSource::zeroed(&plan, GENERATION_ZERO)?;
    let mut gradient_source = OwnedGradientSource::zeroed(&plan, GENERATION_ZERO)?;
    let mut parameters = Vec::new();
    let mut gradients = Vec::new();
    for index in 0..plan.parameter_count() {
        let count = usize::try_from(plan.descriptor(index)?.shape().element_count())?;
        let parameter_values: Vec<f32> = (0..count)
            .map(|item| (((index as usize * 19 + item * 7) % 101) as f32 - 50.0) / 37.0)
            .collect();
        let gradient_values: Vec<f32> = (0..count)
            .map(|item| (((index as usize * 11 + item * 13) % 89) as f32 - 44.0) / 29.0)
            .collect();
        parameter_source.write_block(index, 0, &parameter_values)?;
        gradient_source.write_tensor(index as usize, &gradient_values)?;
        parameters.push(parameter_values);
        gradients.push(gradient_values);
    }
    Ok(ParallelStepFixture {
        plan,
        configuration,
        parameters,
        gradients,
        parameter_source,
        gradient_source,
    })
}

fn assert_states_match_bitwise(
    parallel_parameters: &[Vec<f32>],
    parallel_state: &OptimizerState,
    serial_parameters: &dyn OptimizerParameterSource,
    serial_state: &OptimizerState,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        parallel_state.cohort_ages().update_count(),
        serial_state.cohort_ages().update_count()
    );
    assert_eq!(
        parallel_state.cohort_ages().first_beta_product(),
        serial_state.cohort_ages().first_beta_product()
    );
    assert_eq!(
        parallel_state.cohort_ages().second_beta_product(),
        serial_state.cohort_ages().second_beta_product()
    );
    for (index, next_values) in parallel_parameters.iter().enumerate() {
        let mut expected = vec![0.0_f32; next_values.len()];
        serial_parameters.copy_parameter_block(index as u64, 0, &mut expected)?;
        assert_eq!(
            next_values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let parallel_entry = &parallel_state.parameter_states()[index];
        let serial_entry = &serial_state.parameter_states()[index];
        match parallel_entry.first_moment().storage_kind() {
            OptimizerMomentStorageKind::Binary32 => {
                assert_eq!(
                    parallel_entry.first_moment().binary32_values(),
                    serial_entry.first_moment().binary32_values()
                );
                assert_eq!(
                    parallel_entry.second_moment().binary32_values(),
                    serial_entry.second_moment().binary32_values()
                );
            }
            OptimizerMomentStorageKind::BlockwiseQ8 => {
                assert_eq!(
                    parallel_entry.first_moment().blockwise_q8_codes(),
                    serial_entry.first_moment().blockwise_q8_codes()
                );
                assert_eq!(
                    parallel_entry.first_moment().blockwise_q8_scales(),
                    serial_entry.first_moment().blockwise_q8_scales()
                );
                assert_eq!(
                    parallel_entry.second_moment().blockwise_q8_codes(),
                    serial_entry.second_moment().blockwise_q8_codes()
                );
                assert_eq!(
                    parallel_entry.second_moment().blockwise_q8_scales(),
                    serial_entry.second_moment().blockwise_q8_scales()
                );
            }
        }
    }
    Ok(())
}

fn run_scoped(
    dispatched: &AtomicUsize,
    jobs: Vec<super::OptimizerParallelJob<'_>>,
) -> Result<(), OptimizerStepError> {
    dispatched.fetch_add(jobs.len(), Ordering::SeqCst);
    std::thread::scope(|scope| {
        for job in jobs {
            scope.spawn(job);
        }
    });
    Ok(())
}

#[rstest]
#[case::small_adamw32_w4(
    OptimizerVariant::AdamW32,
    &SMALL_GEOMETRY,
    4,
    &[],
    ExpectedDispatch::Inline
)]
#[case::odd_tail_hybrid_w1(
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    &ODD_TAIL_GEOMETRY,
    1,
    &[],
    ExpectedDispatch::Inline
)]
#[case::odd_tail_hybrid_w2_partial_freeze(
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    &ODD_TAIL_GEOMETRY,
    2,
    &[0, 3],
    ExpectedDispatch::Parallel
)]
#[case::odd_tail_adamw32_w4_all_frozen(
    OptimizerVariant::AdamW32,
    &ODD_TAIL_GEOMETRY,
    4,
    &[0, 1, 2, 3, 4, 5, 6, 7],
    ExpectedDispatch::Parallel
)]
#[case::wide_adamw32_w8(
    OptimizerVariant::AdamW32,
    &WIDE_MULTI_BLOCK_GEOMETRY,
    8,
    &[1, 4],
    ExpectedDispatch::Parallel
)]
#[case::wide_hybrid_w16(
    OptimizerVariant::HybridBlockwiseAdamW8Bit,
    &WIDE_MULTI_BLOCK_GEOMETRY,
    16,
    &[0, 5],
    ExpectedDispatch::Parallel
)]
fn should_match_serial_apply_step_bitwise_when_worker_count_and_geometry_vary(
    #[case] variant: OptimizerVariant,
    #[case] geometry: &Geometry,
    #[case] worker_count: usize,
    #[case] frozen_cohorts: &[u64],
    #[case] expected_dispatch: ExpectedDispatch,
) -> Result<(), Box<dyn Error>> {
    // Given: deterministic parameters, gradients, and freeze selection across diverse geometries.
    let fixture = build_fixture(variant, geometry)?;
    let freeze = OptimizerFreezeSelection::new(&fixture.plan, frozen_cohorts)?;
    let initial_state = create_state(
        &fixture.configuration,
        &fixture.plan,
        &fixture.parameter_source,
    )?;
    let serial = apply_step(
        &fixture.plan,
        &fixture.configuration,
        OptimizerStepRequest::new(
            &fixture.parameter_source,
            &fixture.gradient_source,
            &initial_state,
            &freeze,
        ),
        Box::new(StepTransaction::new(
            &fixture.parameter_source,
            GENERATION_ZERO,
            TransactionFault::default(),
            Rc::new(Cell::new(0)),
            Rc::new(Cell::new(0)),
        )),
    )?;
    let (serial_parameters, serial_state) = serial.into_parts();

    // When: apply_step_parallel runs with the requested worker count on the same starting state.
    let parameter_slices: Vec<&[f32]> = fixture.parameters.iter().map(Vec::as_slice).collect();
    let gradient_slices: Vec<&[f32]> = fixture.gradients.iter().map(Vec::as_slice).collect();
    let dispatched = AtomicUsize::new(0);
    let parallel = apply_step_parallel(
        ParallelOptimizerStepInputs {
            plan: &fixture.plan,
            configuration: &fixture.configuration,
            current_generation_id: GENERATION_ZERO,
            current_parameters: &parameter_slices,
            gradients: &gradient_slices,
            current_state: &initial_state,
            freeze_selection: &freeze,
            next_generation_id: GENERATION_ONE.to_owned(),
            worker_count,
        },
        |jobs| run_scoped(&dispatched, jobs),
    )?;

    // Then: job dispatch matches geometry/worker bounds and every output bit matches serial apply_step.
    let job_count = dispatched.load(Ordering::SeqCst);
    match expected_dispatch {
        ExpectedDispatch::Parallel => {
            assert!(
                (2..=worker_count).contains(&job_count),
                "expected 2..={worker_count} parallel jobs, got {job_count}"
            );
        }
        ExpectedDispatch::Inline => {
            assert_eq!(job_count, 0);
        }
    }
    assert_states_match_bitwise(
        &parallel.next_parameters,
        &parallel.next_state,
        serial_parameters.as_ref(),
        &serial_state,
    )
}

fn run_parallel_step_with<RunJobs>(
    fixture: &ParallelStepFixture,
    state: &OptimizerState,
    freeze: &OptimizerFreezeSelection,
    next_generation: &str,
    worker_count: usize,
    executor: RunJobs,
) -> Result<super::ParallelOptimizerStepOutput, OptimizerStepError>
where
    RunJobs: FnMut(Vec<super::OptimizerParallelJob<'_>>) -> Result<(), OptimizerStepError>,
{
    let parameter_slices: Vec<&[f32]> = fixture.parameters.iter().map(Vec::as_slice).collect();
    let gradient_slices: Vec<&[f32]> = fixture.gradients.iter().map(Vec::as_slice).collect();
    apply_step_parallel(
        ParallelOptimizerStepInputs {
            plan: &fixture.plan,
            configuration: &fixture.configuration,
            current_generation_id: GENERATION_ZERO,
            current_parameters: &parameter_slices,
            gradients: &gradient_slices,
            current_state: state,
            freeze_selection: freeze,
            next_generation_id: next_generation.to_owned(),
            worker_count,
        },
        executor,
    )
}

#[test]
fn should_refuse_worker_executor_nonfinite_gradient_and_header_faults_when_parallel_step_runs()
-> Result<(), Box<dyn Error>> {
    // Given: a multi-worker fixture for testing parallel step refusal variants.
    let mut fixture = build_fixture(
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        &ODD_TAIL_GEOMETRY,
    )?;
    let freeze = OptimizerFreezeSelection::new(&fixture.plan, &[])?;
    let initial_state = create_state(
        &fixture.configuration,
        &fixture.plan,
        &fixture.parameter_source,
    )?;

    // When: invalid worker counts, reused generations, failing executors, and NaN gradients run.
    let zero_workers =
        run_parallel_step_with(&fixture, &initial_state, &freeze, GENERATION_ONE, 0, |_| {
            Ok(())
        });
    let reused_generation = run_parallel_step_with(
        &fixture,
        &initial_state,
        &freeze,
        GENERATION_ZERO,
        4,
        |_| Ok(()),
    );
    let worker_failed =
        run_parallel_step_with(&fixture, &initial_state, &freeze, GENERATION_ONE, 4, |_| {
            Err(OptimizerStepError::WorkerFailure)
        });
    fixture.gradients[2][17] = f32::NAN;
    let dispatched = AtomicUsize::new(0);
    let nonfinite = run_parallel_step_with(
        &fixture,
        &initial_state,
        &freeze,
        GENERATION_ONE,
        4,
        |jobs| run_scoped(&dispatched, jobs),
    );

    // Then: every fault reports its exact typed refusal variant without adopting partial state.
    assert_eq!(
        zero_workers.err(),
        Some(OptimizerStepError::InvalidNumericDomain("worker count"))
    );
    assert_eq!(
        reused_generation.err(),
        Some(OptimizerStepError::ParameterGenerationMismatch)
    );
    assert_eq!(worker_failed.err(), Some(OptimizerStepError::WorkerFailure));
    assert_eq!(
        nonfinite.err(),
        Some(OptimizerStepError::NonFinite("gradient"))
    );
    Ok(())
}

#[test]
fn should_refuse_corrupted_frozen_binary32_q8_and_master_values_when_parallel_step_validates_inline()
-> Result<(), Box<dyn Error>> {
    // Given: frozen Binary32 and BlockwiseQ8 states with planted moment and parameter corruptions.
    let mut adamw_fixture = build_fixture(OptimizerVariant::AdamW32, &ODD_TAIL_GEOMETRY)?;
    let frozen_zero = OptimizerFreezeSelection::new(&adamw_fixture.plan, &[0])?;
    let base_adamw = create_state(
        &adamw_fixture.configuration,
        &adamw_fixture.plan,
        &adamw_fixture.parameter_source,
    )?;
    let corrupted_adamw =
        corrupt_first_parameter_binary32_second_moment(&adamw_fixture.plan, &base_adamw, -0.5)?;
    let q8_fixture = build_fixture(
        OptimizerVariant::HybridBlockwiseAdamW8Bit,
        &WIDE_MULTI_BLOCK_GEOMETRY,
    )?;
    let frozen_q8 = OptimizerFreezeSelection::new(&q8_fixture.plan, &[0])?;
    let base_q8 = create_state(
        &q8_fixture.configuration,
        &q8_fixture.plan,
        &q8_fixture.parameter_source,
    )?;
    let corrupted_q8 = corrupt_first_parameter_q8_scale(&q8_fixture.plan, &base_q8, -1.0)?;
    let dispatched = AtomicUsize::new(0);

    // When: parallel steps validate frozen Binary32 moments, frozen master weights, and Q8 scales inline.
    let bad_binary32 = run_parallel_step_with(
        &adamw_fixture,
        &corrupted_adamw,
        &frozen_zero,
        GENERATION_ONE,
        4,
        |jobs| run_scoped(&dispatched, jobs),
    );
    adamw_fixture.parameters[0][0] = f32::INFINITY;
    let bad_master = run_parallel_step_with(
        &adamw_fixture,
        &base_adamw,
        &frozen_zero,
        GENERATION_ONE,
        4,
        |jobs| run_scoped(&dispatched, jobs),
    );
    let bad_q8 = run_parallel_step_with(
        &q8_fixture,
        &corrupted_q8,
        &frozen_q8,
        GENERATION_ONE,
        4,
        |jobs| run_scoped(&dispatched, jobs),
    );

    // Then: every planted frozen-slice corruption is refused inline with its exact typed error.
    assert_eq!(
        bad_binary32.err(),
        Some(OptimizerStepError::OptimizerState(
            OptimizerStateCodecError::InvalidStateValue
        ))
    );
    assert_eq!(
        bad_master.err(),
        Some(OptimizerStepError::NonFinite("master parameter"))
    );
    assert_eq!(
        bad_q8.err(),
        Some(OptimizerStepError::OptimizerState(
            OptimizerStateCodecError::InvalidStateValue
        ))
    );
    Ok(())
}

fn corrupt_first_parameter_binary32_second_moment(
    plan: &ParameterShapePlan,
    base: &OptimizerState,
    bad_value: f32,
) -> Result<OptimizerState, Box<dyn Error>> {
    let mut entries = clone_entries(plan, base)?;
    let first = entries[0]
        .first_moment()
        .binary32_values()
        .ok_or("first binary32")?
        .to_vec();
    let mut second = entries[0]
        .second_moment()
        .binary32_values()
        .ok_or("second binary32")?
        .to_vec();
    second[0] = bad_value;
    entries[0] = OptimizerParameterMomentState::new(
        plan.descriptor(0)?,
        OptimizerMomentStorage::binary32(first),
        OptimizerMomentStorage::binary32(second),
    );
    Ok(rebuild_state(base, entries))
}

fn corrupt_first_parameter_q8_scale(
    plan: &ParameterShapePlan,
    base: &OptimizerState,
    bad_scale: f32,
) -> Result<OptimizerState, Box<dyn Error>> {
    let mut entries = clone_entries(plan, base)?;
    let first_codes = entries[0]
        .first_moment()
        .blockwise_q8_codes()
        .ok_or("first q8 codes")?
        .to_vec();
    let mut first_scales = entries[0]
        .first_moment()
        .blockwise_q8_scales()
        .ok_or("first q8 scales")?
        .to_vec();
    first_scales[0] = bad_scale;
    let second_codes = entries[0]
        .second_moment()
        .blockwise_q8_codes()
        .ok_or("second q8 codes")?
        .to_vec();
    let second_scales = entries[0]
        .second_moment()
        .blockwise_q8_scales()
        .ok_or("second q8 scales")?
        .to_vec();
    entries[0] = OptimizerParameterMomentState::new(
        plan.descriptor(0)?,
        OptimizerMomentStorage::blockwise_q8(OptimizerMomentKind::First, first_codes, first_scales),
        OptimizerMomentStorage::blockwise_q8(
            OptimizerMomentKind::Second,
            second_codes,
            second_scales,
        ),
    );
    Ok(rebuild_state(base, entries))
}

fn rebuild_state(
    base: &OptimizerState,
    entries: Vec<OptimizerParameterMomentState>,
) -> OptimizerState {
    OptimizerState::fresh(
        base.optimizer_variant(),
        entries,
        UpdateCohortAgeState::from_persisted(
            base.cohort_ages().first_beta_product().to_vec(),
            base.cohort_ages().second_beta_product().to_vec(),
            base.cohort_ages().update_count(),
        ),
        base.parameter_generation_id().to_owned(),
    )
}
