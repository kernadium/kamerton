//! Paired training/reset adoption, continuation, and refusal controls for the native owner.

use super::test_support::{Fixture, engine, initialization};
use super::{ComputeProfile, EngineError, Target};
use crate::runner::ResetAction;
use kamerton_configuration::{OptimizerVariant, ParameterShapePlan};
use kamerton_host_optimizer::{OptimizerFreezeSelection, OptimizerResetCoordinate};
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::binary32_adamw(ComputeProfile::Binary32, OptimizerVariant::AdamW32)]
#[case::bfloat16_hybrid(ComputeProfile::BFloat16, OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_match_separate_native_operations_when_complete_train_step_is_composed(
    #[case] profile: ComputeProfile,
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: independently initialized identical native owners and ordinary optimizer lineage.
    let mut fixture = Fixture::tiny(profile)?;
    fixture.variant = variant;
    let mut composed = engine(fixture)?;
    let mut fixture = Fixture::tiny(profile)?;
    fixture.variant = variant;
    let mut separate = engine(fixture)?;
    let lineage = initialization(&composed)?;
    let mut composed_state = composed.initialize_optimizer(&lineage)?;
    let mut separate_state = separate.initialize_optimizer(&lineage)?;
    let plan = ParameterShapePlan::new(&composed.model());
    let freeze = OptimizerFreezeSelection::new(&plan, &[])?;

    // When: one complete candidate is composed, while the control runs the same native owners.
    let bound = composed.bind_training_input(vec![0.1; 4], 2)?;
    let result = composed.train_step_borrowed(
        &mut composed_state,
        &bound,
        "ordered.0000",
        Target::MeanSquaredError(&[0.0; 4]),
        &freeze,
        &lineage,
    )?;
    separate.forward(vec![0.1; 4], 2, "ordered.0000")?;
    let control = separate.backward(Target::MeanSquaredError(&[0.0; 4]), "ordered.0000")?;
    separate.apply_optimizer(&mut separate_state, control.gradients(), &freeze, &lineage)?;

    // Then: native observations, transaction generation, and all serialized state match bitwise.
    assert_eq!(result.loss().to_bits(), control.loss().to_bits());
    assert_eq!(result.gradients.values, control.gradients.values);
    assert_eq!(
        composed.parameters.dump()?.into_parts(),
        separate.parameters.dump()?.into_parts()
    );
    assert_eq!(
        composed.dump_optimizer(&composed_state, &lineage)?,
        separate.dump_optimizer(&separate_state, &lineage)?
    );
    assert!(composed.forward_state().is_none());
    assert_eq!(composed.compute_bias, separate.compute_bias);
    assert_ne!(
        composed.compute_bias.as_deref(),
        Some([0.5_f32; 2].as_slice())
    );
    Ok(())
}

#[test]
fn should_preserve_all_live_owners_when_training_target_is_nonfinite() -> Result<(), Box<dyn Error>>
{
    // Given: live activation authority and exact current master/optimizer artifacts.
    let mut native = engine(Fixture::tiny(ComputeProfile::BFloat16)?)?;
    let lineage = initialization(&native)?;
    let mut state = native.initialize_optimizer(&lineage)?;
    native.forward(vec![0.1; 4], 2, "existing")?;
    let cache = native.dump_cache()?;
    let parameters = native.parameters.dump()?.into_parts();
    let optimizer = native.dump_optimizer(&state, &lineage)?;
    let plan = ParameterShapePlan::new(&native.model());
    let freeze = OptimizerFreezeSelection::new(&plan, &[])?;

    // When: a pure training candidate encounters a nonfinite raw target.
    let bound = native.bind_training_input(vec![0.1; 4], 2)?;
    let result = native.train_step_borrowed(
        &mut state,
        &bound,
        "refused",
        Target::MeanSquaredError(&[f32::NAN; 4]),
        &freeze,
        &lineage,
    );

    // Then: neither live owner nor prior activation authority is partially adopted.
    assert!(matches!(
        result,
        Err(crate::runner::CompositionError::Graph(
            EngineError::NonFinite
        ))
    ));
    assert_eq!(native.dump_cache()?, cache);
    assert_eq!(native.parameters.dump()?.into_parts(), parameters);
    assert_eq!(native.dump_optimizer(&state, &lineage)?, optimizer);
    Ok(())
}

#[rstest]
#[case::adamw(OptimizerVariant::AdamW32)]
#[case::hybrid(OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_adopt_shared_reset_material_with_native_domain_when_explicit_reset_is_composed(
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: a batch-free native owner, exact lineage, and the current authenticated ledger.
    let mut fixture = Fixture::tiny(ComputeProfile::BFloat16)?;
    fixture.batch = None;
    fixture.variant = variant;
    let mut native = engine(fixture)?;
    let lineage = initialization(&native)?;
    let mut state = native.initialize_optimizer(&lineage)?;
    native.forward(vec![0.1; 4], 2, "existing")?;
    let ledger = native.dump_optimizer(&state, &lineage)?;
    let pre_generation = native.parameters.registry.generation_id().to_owned();
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    // Output bias is not reset by this coordinate. Poison only its old compute cache so failure
    // to rebuild during reset cannot hide behind equal pre/post master bias values.
    native.compute_bias = Some(vec![-1.0; 2]);
    let _setup_reads = super::parameters::take_bias_reads();

    // When: explicit reset constructs all shared material and native compute stores before adoption.
    let result = native.reset_neurons(
        &mut state,
        &lineage,
        ResetAction {
            coordinates: &coordinates,
            ledger: ledger.neuron_reset_generation_ledger_bytes(),
            request_sha256: &kamerton_cryptography::sha256_hex(b"explicit reset request"),
        },
    )?;

    // Then: exact native transaction hashing, state lineage, and event adoption agree.
    assert!(native.forward_state().is_none());
    assert_eq!(super::parameters::take_bias_reads(), 2);
    assert_eq!(
        native.compute_bias.as_deref(),
        Some([0.5_f32; 2].as_slice())
    );
    assert_ne!(native.parameters.registry.generation_id(), pre_generation);
    assert_eq!(state.optimizer_state().cohort_ages().update_count(), 0);
    assert_eq!(
        result.parameters.into_parts(),
        native.parameters.dump()?.into_parts()
    );
    assert_eq!(result.optimizer, native.dump_optimizer(&state, &lineage)?);
    assert_native_reset_domain(&native, &result.event)?;
    Ok(())
}

fn assert_native_reset_domain(native: &super::Engine, event: &[u8]) -> Result<(), Box<dyn Error>> {
    let generation = native.parameters.registry.generation_id();
    let member = format!(",\"post_parameter_generation_id\":\"{generation}\"");
    let text = std::str::from_utf8(event)?;
    assert_eq!(text.matches(&member).count(), 1);
    let projection = text.replace(&member, "");
    let mut digest = kamerton_cryptography::Sha256::new();
    digest.update(b"kamerton:rust_optimized:reset-transaction:1\0");
    digest.update(projection.as_bytes());
    assert_eq!(generation, digest.finalize_hex());
    Ok(())
}

#[derive(Debug)]
struct FailingOptimizerExecutor {
    workers: usize,
}

impl crate::kernels::PartitionExecutor for FailingOptimizerExecutor {
    fn workers(&self) -> usize {
        self.workers
    }

    fn execute(
        &self,
        _jobs: Vec<crate::kernels::ScopedPartitionJob<'_>>,
    ) -> Result<(), crate::kernels::KernelError> {
        Err(crate::kernels::KernelError::WorkerFailure)
    }
}

#[test]
fn should_report_worker_failure_and_preserve_owners_when_parallel_optimizer_executor_fails()
-> Result<(), Box<dyn Error>> {
    // Given: a multi-worker native engine whose parameter count exceeds the parallel threshold.
    let mut fixture = Fixture::tiny(ComputeProfile::Binary32)?;
    fixture.model = kamerton_configuration::ModelConfiguration::new(
        kamerton_configuration::ModelConfigurationValues {
            input_width: 32,
            model_width: 32,
            intermediate_width: 64,
            block_count: 2,
            output_width: 16,
            output_bias: true,
            rms_epsilon: 1.0,
        },
    )?;
    fixture.workers = 4;
    let mut native = engine(fixture)?;
    let lineage = initialization(&native)?;
    let mut state = native.initialize_optimizer(&lineage)?;
    let plan = ParameterShapePlan::new(&native.model());
    let freeze = OptimizerFreezeSelection::new(&plan, &[])?;
    native.forward(vec![0.1; 64], 2, "worker-fail")?;
    let backward = native.backward(Target::MeanSquaredError(&[0.0; 32]), "worker-fail")?;
    let parameters_before = native.parameters.dump()?.into_parts();
    let optimizer_before = native.dump_optimizer(&state, &lineage)?;
    native.execution.executor = Some(std::sync::Arc::new(FailingOptimizerExecutor { workers: 4 }));

    // When: apply_optimizer dispatches parallel slices to an executor that fails.
    let outcome = native.apply_optimizer(&mut state, backward.gradients(), &freeze, &lineage);

    // Then: the failure reports OptimizerStepError::WorkerFailure and preserves both live owners.
    assert!(matches!(
        outcome,
        Err(crate::runner::CompositionError::Step(
            kamerton_host_optimizer::OptimizerStepError::WorkerFailure
        ))
    ));
    assert_eq!(native.parameters.dump()?.into_parts(), parameters_before);
    assert_eq!(native.dump_optimizer(&state, &lineage)?, optimizer_before);
    Ok(())
}
