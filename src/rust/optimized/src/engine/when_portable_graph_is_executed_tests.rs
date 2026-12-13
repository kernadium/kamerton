//! Actual full/narrow graph behavior through the portable route's ascending-K output lanes.

use super::test_support::{Fixture, assert_backward_bits, backward_bits_match, engine};
use super::{ComputeProfile, Engine, EngineError, Target, offered_executions};
use crate::kernels::when_portable_pool_output_lanes_are_used_tests::DescendingContraction;
use crate::kernels::{KernelError, MatrixProductExecution, ScalarOutputLanes};
use crate::runner::{compose_engine, persistent_execution, portable_execution};
use kamerton_configuration::{AdmittedConfiguration, ConfigurationRecord, serialize_configuration};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack, encode_tensorpack};
use rstest::rstest;
use std::{
    error::Error,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

fn source(profile: ComputeProfile, batch: usize) -> Result<Engine, EngineError> {
    let mut fixture = Fixture::tiny(profile)?;
    fixture.model =
        kamerton_configuration::test_support::model_configuration(17, 19, 35, 1, 17, true)?;
    fixture.batch = Some(batch);
    fixture.workers = 2;
    fixture.matrix_value = 1.0 / 64.0;
    fixture.varied_parameters = true;
    engine(fixture)
}

fn configuration(source: &Engine, provider: &str) -> Result<AdmittedConfiguration, EngineError> {
    let offering = offered_executions()?
        .into_iter()
        .find(|route| {
            route.provider_id() == provider
                && route.compute_data_type()
                    == source
                        .configuration
                        .execution_configuration()
                        .compute_data_type()
        })
        .ok_or(EngineError::Execution)?;
    let record = ConfigurationRecord::new(
        source.model(),
        source.configuration.optimizer_configuration().copied(),
        offering,
        source.configuration.workload_configuration().copied(),
    );
    let bytes = serialize_configuration(&record)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

fn logical_cache(engine: &Engine) -> Result<Vec<u8>, EngineError> {
    let bytes = engine.dump_cache()?;
    let mut records = decode_tensorpack(
        &bytes,
        &sha256_hex(&bytes),
        TensorPackResourceBudget::new(bytes.len() as u64, 100, bytes.len() as u64),
    )?;
    // Exactly this authority leaf differs between separately admitted owners;
    // all real tensor/statistic bytes and remaining identity fields remain compared.
    records.retain(|record| record.name().as_str() != "metadata.configuration_sha256");
    Ok(encode_tensorpack(records)?)
}

#[rstest]
#[case::bf16_scoped_full(ComputeProfile::BFloat16, 33, false)]
#[case::fp32_scoped_full(ComputeProfile::Binary32, 33, false)]
#[case::bf16_pool_full(ComputeProfile::BFloat16, 33, true)]
#[case::fp32_pool_full(ComputeProfile::Binary32, 33, true)]
#[case::bf16_pool_narrow(ComputeProfile::BFloat16, 3, true)]
#[case::fp32_pool_narrow(ComputeProfile::Binary32, 3, true)]
fn should_preserve_declared_scalar_bits_when_simd_runs_the_complete_graph(
    #[case] profile: ComputeProfile,
    #[case] batch: usize,
    #[case] pool_control: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: both dtype stores, tail dimensions, bias, and the same ascending-K mechanism.
    let baseline = source(profile, batch)?;
    let mut control = baseline;
    if pool_control {
        // Private scalar reference composition, never admitted as a public engine route.
        control.execution = persistent_execution(2, crate::engine::MINIMUM_WORK_PER_WORKER)?;
        control.execution.output_lanes = Some(Arc::new(ScalarOutputLanes));
    } else {
        // Preserve the independent scoped scalar graph oracle without a public scalar route.
        control.execution = MatrixProductExecution {
            workers: 2,
            minimum_work_per_worker: crate::engine::MINIMUM_WORK_PER_WORKER,
            executor: None,
            output_lanes: None,
            completed_products: None,
        };
    }
    let baseline = source(profile, batch)?;
    let proposed = configuration(&baseline, "project_owned_portable")?;
    let mut simd = compose_engine(baseline.parameters, proposed, 2)?;
    let input: Vec<_> = (0..batch * 17)
        .map(|index| (index as f32 % 37.0 - 18.0) / 17.0)
        .collect();
    // When: actual portable forward/cache/backward uses the selected lanes on owned workers.
    control.forward(input.clone(), batch, "simd_graph")?;
    simd.forward(input.clone(), batch, "simd_graph")?;
    let cache = logical_cache(&simd)?;
    assert_eq!(logical_cache(&control)?, cache);
    let target = vec![0.25; batch * 17];
    let expected = control.backward(Target::MeanSquaredError(&target), "simd_graph")?;
    let actual = simd.backward(Target::MeanSquaredError(&target), "simd_graph")?;
    // Then: all graph stores/statistics, gradients/loss and one-use authority match exactly.
    assert_backward_bits(&expected, &actual)?;
    assert!(simd.forward_state().is_none());
    simd.forward(input, batch, "simd_graph")?;
    assert_eq!(logical_cache(&simd)?, cache);
    let repeated = simd.backward(Target::MeanSquaredError(&target), "simd_graph")?;
    assert_backward_bits(&actual, &repeated)?;
    Ok(())
}

fn composed(
    profile: ComputeProfile,
    batch: usize,
    provider: &str,
    execution: MatrixProductExecution,
) -> Result<Engine, Box<dyn Error>> {
    let baseline = source(profile, batch)?;
    let configuration = configuration(&baseline, provider)?;
    Ok(Engine::new_with_execution(
        baseline.parameters,
        configuration,
        execution,
    )?)
}

#[rstest]
#[case::bf16_full(ComputeProfile::BFloat16, 33)]
#[case::fp32_full(ComputeProfile::Binary32, 33)]
#[case::bf16_narrow(ComputeProfile::BFloat16, 3)]
#[case::fp32_narrow(ComputeProfile::Binary32, 3)]
fn should_keep_every_graph_bit_when_portable_lanes_run_inline_or_pooled(
    #[case] profile: ComputeProfile,
    #[case] batch: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: one portable identity with inline and pooled scheduling; the pool splits over three
    // workers at the smallest threshold, and a planted descending contraction order runs on the
    // same pool under the same portable identity.
    let mut planted_execution = persistent_execution(3, 1)?;
    planted_execution.output_lanes = Some(Arc::new(DescendingContraction));
    let mut planted = composed(profile, batch, "project_owned_portable", planted_execution)?;
    let mut routes = [
        composed(
            profile,
            batch,
            "project_owned_portable",
            portable_execution(1, crate::engine::MINIMUM_WORK_PER_WORKER)?,
        )?,
        composed(
            profile,
            batch,
            "project_owned_portable",
            portable_execution(3, 1)?,
        )?,
    ];
    let input: Vec<_> = (0..batch * 17)
        .map(|index| (index as f32 % 37.0 - 18.0) / 17.0)
        .collect();
    let target = vec![0.25; batch * 17];
    // When: each runs the complete forward, cache and backward graph on the same input.
    let mut caches = Vec::new();
    let mut backwards = Vec::new();
    for route in &mut routes {
        route.forward(input.clone(), batch, "portable_graph")?;
        caches.push(logical_cache(route)?);
        backwards.push(route.backward(Target::MeanSquaredError(&target), "portable_graph")?);
    }
    planted.forward(input, batch, "portable_graph")?;
    let planted_cache = logical_cache(&planted)?;
    let planted_backward = planted.backward(Target::MeanSquaredError(&target), "portable_graph")?;
    // Then: every cache, loss and gradient bit agrees, and the same comparison catches the order.
    // BF16 stores can round a reordered forward back to the same cache bytes, so the control
    // judges the whole compared set: cache, loss and gradients.
    assert_eq!(caches[0], caches[1], "inline portable versus portable pool");
    assert_backward_bits(&backwards[0], &backwards[1])?;
    let planted_matches =
        planted_cache == caches[0] && backward_bits_match(&backwards[0], &planted_backward)?;
    assert!(
        !planted_matches,
        "a planted descending order must change a compared bit"
    );
    Ok(())
}

#[rstest]
#[case::native_pool(true)]
#[case::single_worker(false)]
fn should_admit_one_portable_identity_with_its_owned_scheduling(
    #[case] pooled: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: the same portable identity on a threaded host or a thread-free one-worker host.
    let execution = if pooled {
        portable_execution(2, 1)?
    } else {
        portable_execution(1, crate::engine::MINIMUM_WORK_PER_WORKER)?
    };
    // When: the engine authenticates its actual portable arithmetic and scheduler.
    let owner = composed(
        ComputeProfile::BFloat16,
        3,
        "project_owned_portable",
        execution,
    )?;
    // Then: neither scheduling choice creates another public configuration identity.
    assert_eq!(owner.execution.executor.is_some(), pooled);
    assert_eq!(
        owner.configuration.execution_configuration().provider_id(),
        "project_owned_portable"
    );
    Ok(())
}

#[test]
fn should_keep_existing_authority_when_an_actual_portable_backward_job_unwinds()
-> Result<(), Box<dyn Error>> {
    // Given: a portable BF16 graph with its selected lanes, pooled jobs and current cache.
    let baseline = source(ComputeProfile::BFloat16, 3)?;
    let configuration = configuration(&baseline, "project_owned_portable")?;
    let mut execution = portable_execution(2, 1)?;
    let fail_next = Arc::new(AtomicBool::new(false));
    execution.executor = Some(Arc::new(
        super::when_persistent_workers_execute_graphs_tests::PlantedFailure {
            actual: execution.executor.take().ok_or("owned pool absent")?,
            fail_next: fail_next.clone(),
        },
    ));
    let mut simd = Engine::new_with_execution(baseline.parameters, configuration, execution)?;
    simd.forward(vec![0.25; 51], 3, "current")?;
    let cache = simd.dump_cache()?;
    fail_next.store(true, Ordering::SeqCst);
    // When: one real candidate job completes before its planted failure.
    let result = simd.backward(Target::MeanSquaredError(&[0.0; 51]), "current");
    // Then: survivors join, authority remains byte-identical, and the same workers recover.
    assert!(matches!(
        result,
        Err(EngineError::Kernel(KernelError::WorkerFailure))
    ));
    assert_eq!(cache, simd.dump_cache()?);
    simd.backward(Target::MeanSquaredError(&[0.0; 51]), "current")?;
    assert!(simd.forward_state().is_none());
    Ok(())
}

#[rstest]
#[case::scalar_substitution(true)]
#[case::missing_portable_lanes(false)]
fn should_refuse_mismatched_mechanisms_when_source_identity_is_composed(
    #[case] scalar_backend: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: the exact portable source identity and an explicitly incompatible mechanism.
    let baseline = source(ComputeProfile::BFloat16, 3)?;
    let configuration = configuration(&baseline, "project_owned_portable")?;
    let mut execution = portable_execution(2, 1)?;
    execution.output_lanes = if scalar_backend {
        Some(Arc::new(ScalarOutputLanes))
    } else {
        None
    };
    // When: scalar or missing output lanes contradict the exact identity.
    let result = Engine::new_with_execution(baseline.parameters, configuration, execution);
    // Then: no identity is silently substituted and no partial engine escapes.
    assert!(matches!(result, Err(EngineError::Execution)));
    Ok(())
}

#[test]
fn should_refuse_missing_pool_when_portable_execution_has_multiple_workers()
-> Result<(), Box<dyn Error>> {
    // Given: a genuinely multi-worker portable composition with its actual lanes retained.
    let mut execution = portable_execution(2, crate::engine::MINIMUM_WORK_PER_WORKER)?;
    execution.executor = None;
    // When: the owner tries to admit a scheduler that would launch per-operation threads.
    let result = composed(
        ComputeProfile::BFloat16,
        3,
        "project_owned_portable",
        execution,
    );
    // Then: the ordinary portable route requires its retained pool, never a hidden scheduler.
    assert!(result.is_err_and(|error| matches!(
        error.downcast_ref::<EngineError>(),
        Some(EngineError::Execution)
    )));
    Ok(())
}

#[test]
fn should_match_all_bits_across_one_four_and_sixteen_workers_when_packed_portable_graph_runs()
-> Result<(), Box<dyn Error>> {
    // Given: identical portable BF16 models with packed panels on 1, 4, and 16 workers.
    let batch = 33;
    let mut one = composed(
        ComputeProfile::BFloat16,
        batch,
        "project_owned_portable",
        portable_execution(1, 1)?,
    )?;
    let mut four = composed(
        ComputeProfile::BFloat16,
        batch,
        "project_owned_portable",
        portable_execution(4, 1)?,
    )?;
    let mut sixteen = composed(
        ComputeProfile::BFloat16,
        batch,
        "project_owned_portable",
        portable_execution(16, 1)?,
    )?;
    assert!(one.packed_weights.iter().any(Option::is_some));
    let input: Vec<_> = (0..batch * 17)
        .map(|index| (index as f32 % 37.0 - 18.0) / 17.0)
        .collect();
    let target = vec![0.25; batch * 17];

    // When: all three worker counts execute forward, cache dump, and backward.
    one.forward(input.clone(), batch, "workers_inv")?;
    four.forward(input.clone(), batch, "workers_inv")?;
    sixteen.forward(input, batch, "workers_inv")?;
    let cache_1 = logical_cache(&one)?;
    let cache_4 = logical_cache(&four)?;
    let cache_16 = logical_cache(&sixteen)?;
    let bwd_1 = one.backward(Target::MeanSquaredError(&target), "workers_inv")?;
    let bwd_4 = four.backward(Target::MeanSquaredError(&target), "workers_inv")?;
    let bwd_16 = sixteen.backward(Target::MeanSquaredError(&target), "workers_inv")?;

    // Then: caches, losses, and every gradient bit are bit-identical across 1, 4, and 16 workers.
    assert_eq!(cache_1, cache_4);
    assert_eq!(cache_1, cache_16);
    assert_backward_bits(&bwd_1, &bwd_4)?;
    assert_backward_bits(&bwd_1, &bwd_16)?;
    Ok(())
}

#[test]
fn should_replace_packed_weights_when_prepared_compute_generation_changes()
-> Result<(), Box<dyn Error>> {
    // Given: a portable BF16 engine with initial packed weight panels and a distinct second seed.
    let batch = 5;
    let mut engine = composed(
        ComputeProfile::BFloat16,
        batch,
        "project_owned_portable",
        portable_execution(2, 1)?,
    )?;
    let input: Vec<_> = (0..batch * 17)
        .map(|index| (index as f32 % 23.0 - 11.0) / 19.0)
        .collect();
    engine.forward(input.clone(), batch, "gen_before")?;
    let before_cache = logical_cache(&engine)?;
    let alt_parameters = super::Parameters::initialize(engine.model(), 0x55AA)?;
    let dump = alt_parameters.dump()?;
    let mut scalar_ref = source(ComputeProfile::BFloat16, batch)?;
    scalar_ref.load_parameters(&engine.model(), dump.bytes(), dump.artifact())?;

    // When: the portable engine adopts the new generation through load_parameters.
    let model = engine.model();
    engine.load_parameters(&model, dump.bytes(), dump.artifact())?;
    engine.forward(input.clone(), batch, "gen_after")?;
    scalar_ref.forward(input, batch, "gen_after")?;
    let after_cache = logical_cache(&engine)?;
    let expected_cache = logical_cache(&scalar_ref)?;

    // Then: packed weights were regenerated with PreparedCompute and match the new generation bit-for-bit.
    assert_ne!(before_cache, after_cache);
    assert_eq!(after_cache, expected_cache);
    Ok(())
}
