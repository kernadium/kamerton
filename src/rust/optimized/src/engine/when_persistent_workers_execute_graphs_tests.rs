//! Engine transaction and exact same-route output controls, not numerical admission.

use super::test_support::{Fixture, assert_backward_bits, engine};
use super::{ComputeProfile, Engine, EngineError, Target};
use crate::kernels::{KernelError, PartitionExecutor, ScopedPartitionJob};
use crate::runner::portable_execution;
use rstest::rstest;
use std::{
    error::Error,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

fn fixture(profile: ComputeProfile) -> Result<Fixture, EngineError> {
    let mut fixture = Fixture::tiny(profile)?;
    fixture.batch = Some(9);
    fixture.workers = 2;
    fixture.matrix_value = 0.125;
    Ok(fixture)
}

#[rstest]
#[case::bf16(ComputeProfile::BFloat16)]
#[case::fp32(ComputeProfile::Binary32)]
fn should_preserve_cache_and_gradient_bits_when_a_pool_runs_the_complete_graph(
    #[case] profile: ComputeProfile,
) -> Result<(), Box<dyn Error>> {
    // Given: the same ordinary non-golden graph inputs with independently owned scheduling.
    let mut baseline = engine(fixture(profile)?)?;
    let source = engine(fixture(profile)?)?;
    let mut pooled = Engine::new_with_execution(
        source.parameters,
        source.configuration,
        portable_execution(2, 1)?,
    )?;
    let input: Vec<_> = (0..18).map(|index| (index as f32 - 7.0) / 7.0).collect();
    // When: forward, native cache retention and backward run through actual rust_optimized mechanisms.
    baseline.forward(input.clone(), 9, "pool_control")?;
    pooled.forward(input, 9, "pool_control")?;
    let cache = baseline.dump_cache()?;
    assert_eq!(cache, pooled.dump_cache()?);
    let target = [0.25; 18];
    let expected = baseline.backward(Target::MeanSquaredError(&target), "pool_control")?;
    let actual = pooled.backward(Target::MeanSquaredError(&target), "pool_control")?;
    // Then: row-owned normalization, both contraction routes and stores preserve all bits.
    assert_backward_bits(&expected, &actual)?;
    assert!(pooled.forward_state().is_none());
    Ok(())
}

#[derive(Debug)]
pub(super) struct PlantedFailure {
    pub(super) actual: Arc<dyn PartitionExecutor>,
    pub(super) fail_next: Arc<AtomicBool>,
}

impl PartitionExecutor for PlantedFailure {
    fn workers(&self) -> usize {
        self.actual.workers()
    }

    fn execute(&self, mut jobs: Vec<ScopedPartitionJob<'_>>) -> Result<(), KernelError> {
        if self.fail_next.swap(false, Ordering::SeqCst) {
            let job = jobs.pop().ok_or(KernelError::InvalidExecution)?;
            jobs.push(Box::new(move || {
                job();
                std::panic::resume_unwind(Box::new("planted completed graph job failure"));
            }));
        }
        self.actual.execute(jobs)
    }
}

#[test]
fn should_preserve_activation_authority_when_a_completed_worker_job_unwinds()
-> Result<(), Box<dyn Error>> {
    // Given: an actual pooled forward has current activation authority and retained cache bytes.
    let source = engine(fixture(ComputeProfile::Binary32)?)?;
    let mut execution = portable_execution(2, 1)?;
    let fail_next = Arc::new(AtomicBool::new(false));
    execution.executor = Some(Arc::new(PlantedFailure {
        actual: execution.executor.take().ok_or("owned pool absent")?,
        fail_next: fail_next.clone(),
    }));
    let mut pooled =
        Engine::new_with_execution(source.parameters, source.configuration, execution)?;
    pooled.forward(vec![0.25; 18], 9, "original")?;
    let cache = pooled.dump_cache()?;
    fail_next.store(true, Ordering::SeqCst);
    // When: a new forward's actual candidate job completes and then fails before publication.
    let refused = pooled.forward(vec![0.5; 18], 9, "refused");
    // Then: failure is typed, old authority remains intact, and the same pool recovers.
    assert!(matches!(
        refused,
        Err(EngineError::Kernel(KernelError::WorkerFailure))
    ));
    assert_eq!(pooled.dump_cache()?, cache);
    pooled.backward(Target::MeanSquaredError(&[0.25; 18]), "original")?;
    pooled.forward(vec![0.5; 18], 9, "recovered")?;
    Ok(())
}

#[rstest]
#[case::mismatched_capacity(3, 1)]
#[case::zero_workers(0, 1)]
#[case::zero_threshold(2, 0)]
fn should_refuse_invalid_geometry_when_the_engine_is_composed(
    #[case] workers: usize,
    #[case] threshold: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: a real pool and execution geometry naming a different worker count.
    let source = engine(fixture(ComputeProfile::Binary32)?)?;
    let mut execution = portable_execution(2, 1)?;
    execution.workers = workers;
    execution.minimum_work_per_worker = threshold;
    // When: engine construction validates explicit scheduling before numerical adoption.
    let result = Engine::new_with_execution(source.parameters, source.configuration, execution);
    // Then: no hidden capacity substitution or partially constructed engine is returned.
    assert!(matches!(result, Err(EngineError::Execution)));
    Ok(())
}

#[rstest]
#[case::bf16_mse(
    ComputeProfile::BFloat16,
    kamerton_configuration::LossIdentity::MeanSquaredError
)]
#[case::fp32_mse(
    ComputeProfile::Binary32,
    kamerton_configuration::LossIdentity::MeanSquaredError
)]
#[case::bf16_ce(
    ComputeProfile::BFloat16,
    kamerton_configuration::LossIdentity::SoftmaxCrossEntropy
)]
#[case::fp32_ce(
    ComputeProfile::Binary32,
    kamerton_configuration::LossIdentity::SoftmaxCrossEntropy
)]
fn should_preserve_all_bits_when_one_and_sixteen_workers_run_non_projection_steps(
    #[case] profile: ComputeProfile,
    #[case] loss_identity: kamerton_configuration::LossIdentity,
) -> Result<(), Box<dyn Error>> {
    // Given: identical multi-row models executed with 1 worker vs 16 pooled workers so RMSNorm,
    // SwiGLU, residual, BF16 stores, and loss all partition across all 16 workers.
    let mut spec = Fixture::tiny(profile)?;
    spec.model = kamerton_configuration::ModelConfiguration::new(
        kamerton_configuration::ModelConfigurationValues {
            input_width: 16,
            model_width: 32,
            intermediate_width: 64,
            block_count: 2,
            output_width: 16,
            output_bias: true,
            rms_epsilon: 1.0e-5,
        },
    )?;
    spec.batch = Some(64);
    spec.loss = loss_identity;
    spec.matrix_value = 0.0625;
    spec.varied_parameters = true;
    let base_source = engine(Fixture {
        model: spec.model,
        profile,
        batch: spec.batch,
        loss: loss_identity,
        variant: spec.variant,
        workers: 1,
        matrix_value: spec.matrix_value,
        varied_parameters: true,
    })?;
    let pooled_source = engine(spec)?;
    let mut single = Engine::new_with_execution(
        base_source.parameters,
        base_source.configuration,
        portable_execution(1, 1)?,
    )?;
    let mut sixteen = Engine::new_with_execution(
        pooled_source.parameters,
        pooled_source.configuration,
        portable_execution(16, 1)?,
    )?;
    let input: Vec<f32> = (0..64 * 16)
        .map(|index| ((index * 17) % 97) as f32 / 64.0 - 0.75)
        .collect();
    // When: complete forward, cache capture, and backward execute on 1 vs 16 workers.
    single.forward(input.clone(), 64, "byte_identity_1_vs_16")?;
    sixteen.forward(input, 64, "byte_identity_1_vs_16")?;
    assert_eq!(single.dump_cache()?, sixteen.dump_cache()?);
    let mse_target: Vec<f32> = (0..64 * 16)
        .map(|index| ((index * 13) % 53) as f32 / 64.0 - 0.4)
        .collect();
    let ce_labels: Vec<u32> = (0..64).map(|row| (row * 5) as u32 % 16).collect();
    let target = match loss_identity {
        kamerton_configuration::LossIdentity::MeanSquaredError => {
            Target::MeanSquaredError(&mse_target)
        }
        kamerton_configuration::LossIdentity::SoftmaxCrossEntropy => {
            Target::SoftmaxCrossEntropy(&ce_labels)
        }
    };
    let expected = single.backward(target, "byte_identity_1_vs_16")?;
    let actual = sixteen.backward(target, "byte_identity_1_vs_16")?;
    // Then: forward cache, scalar loss, input gradient, and every parameter gradient match bit-for-bit.
    assert_backward_bits(&expected, &actual)?;
    Ok(())
}
