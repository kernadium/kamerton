//! CPU exercises the same complete model, optimizer and adoption implementation as GPU.

use crate::engine::when_cpu_graph_is_executed_tests::execution;
use crate::engine::{BurnGraphTarget, initialize_cpu_unregistered};
use kamerton_configuration::{LossIdentity, OptimizerVariant};
use kamerton_contracts::v1::TensorShape;
use std::error::Error;

pub(super) struct PreparedCpuTrainingFixture {
    pub(super) state: crate::BurnTrainingState,
    pub(super) input_shape: TensorShape,
    pub(super) input: Vec<f32>,
    pub(super) target_shape: TensorShape,
    pub(super) target_values: Vec<f32>,
}

pub(super) fn prepare_cpu_training_fixture(
    dtype: &str,
    variant: OptimizerVariant,
) -> Result<PreparedCpuTrainingFixture, Box<dyn Error>> {
    let configuration = crate::test_support::with_execution(
        crate::test_support::training_configuration(variant)?,
        &execution(dtype),
    )?;
    let engine = initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;
    let state = crate::test_support::training_state(configuration, engine)?;
    let workload = state
        .configuration()
        .workload_configuration()
        .ok_or("workload absent")?;
    let model = state.configuration().model_configuration();
    let input_shape = TensorShape::new(&[
        u64::try_from(workload.batch_size())?,
        u64::try_from(model.input_width())?,
    ])?;
    let target_shape = TensorShape::new(&[
        u64::try_from(workload.batch_size())?,
        u64::try_from(model.output_width())?,
    ])?;
    let input = vec![0.25_f32; input_shape.element_count() as usize];
    let target_values = vec![0.5_f32; target_shape.element_count() as usize];
    Ok(PreparedCpuTrainingFixture {
        state,
        input_shape,
        input,
        target_shape,
        target_values,
    })
}

#[rstest::rstest]
#[case::bf16_adamw("bf16", OptimizerVariant::AdamW32)]
#[case::bf16_q8("bf16", OptimizerVariant::HybridBlockwiseAdamW8Bit)]
#[case::fp32_adamw("fp32", OptimizerVariant::AdamW32)]
#[case::fp32_q8("fp32", OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_adopt_cpu_candidates_when_both_stores_and_optimizer_representations_execute(
    #[case] dtype: &str,
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: the existing complete mandatory optimizer fixtures, explicitly selected on Flex.
    let PreparedCpuTrainingFixture {
        mut state,
        input_shape,
        input,
        target_shape,
        target_values,
    } = prepare_cpu_training_fixture(dtype, variant)?;
    let workload = state
        .configuration()
        .workload_configuration()
        .ok_or("workload absent")?;
    let class_shape = TensorShape::new(&[u64::try_from(workload.batch_size())?])?;
    let classes = vec![0; workload.batch_size() as usize];
    let target = match workload.loss_identity().ok_or("loss absent")? {
        LossIdentity::MeanSquaredError => BurnGraphTarget::MeanSquaredError {
            shape: &target_shape,
            values: &target_values,
        },
        LossIdentity::SoftmaxCrossEntropy => BurnGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &classes,
        },
    };
    let before = state.engine().parameter_generation_id().clone();
    let before_count = state.optimizer_state().cohort_ages().update_count_value();
    // When: complete reverse and manual optimizer work produce a private resident candidate.
    let prediction = state.forward(&input_shape, &input, "cpu-training")?;
    let candidate = state.prepare_training_step(&prediction, &target, "cpu-training")?;
    assert_eq!(candidate.source_parameter_generation_id(), &before);
    let after = candidate.parameter_registry().generation_id().clone();
    state.adopt_training_step(candidate)?;
    // Then: exact generation and counter adoption is atomic and the old tape is invalidated.
    assert_eq!(state.engine().parameter_generation_id(), &after);
    assert_eq!(
        state.optimizer_state().parameter_generation_id(),
        after.as_str()
    );
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        before_count + 1
    );
    assert!(state.engine().activation_cache().is_none());
    Ok(())
}

#[rstest::rstest]
#[case::bf16_mse("bf16", LossIdentity::MeanSquaredError)]
#[case::fp32_mse("fp32", LossIdentity::MeanSquaredError)]
#[case::bf16_ce("bf16", LossIdentity::SoftmaxCrossEntropy)]
#[case::fp32_ce("fp32", LossIdentity::SoftmaxCrossEntropy)]
fn should_repeat_complete_cpu_training_bitwise_when_the_parallel_pool_is_active(
    #[case] dtype: &str,
    #[case] loss: LossIdentity,
) -> Result<(), Box<dyn Error>> {
    // Given: B192/I192/D192/F192 crosses pinned Flex's 192^3 GEMM Rayon threshold.
    // The owned cpu feature enables simd/rayon; the developer invocation binds three threads.
    assert!(
        rayon::current_num_threads() > 1,
        "parallel repeatability requires an actual multi-thread pool"
    );
    let configuration = crate::test_support::with_execution(
        crate::test_support::training_configuration_with_loss(OptimizerVariant::AdamW32, loss)?,
        &execution(dtype),
    )?;
    let configuration =
        crate::test_support::with_dimensions(configuration, [192, 192, 192, 192, 2])?;
    let owner = || -> Result<crate::BurnTrainingState, Box<dyn Error>> {
        let bytes = configuration.serialize()?;
        let configuration = kamerton_configuration::AdmittedConfiguration::admit(
            &bytes,
            bytes.len() as u64,
            &kamerton_configuration::configuration_sha256(&bytes),
        )?;
        let engine = initialize_cpu_unregistered(
            &configuration,
            &crate::test_support::initialization_input(0x123)?,
        )?;
        crate::test_support::training_state(configuration, engine)
    };
    let mut first = owner()?;
    let mut second = owner()?;
    // When: independent initial owners execute two complete reverse/optimizer/adoption steps.
    for ordinal in 0..2 {
        let left = parallel_step(&mut first, loss, ordinal)?;
        let right = parallel_step(&mut second, loss, ordinal)?;
        // Then: predictions, scalar loss and complete parameter/optimizer bytes are bit-identical.
        assert_eq!(left, right);
        assert_eq!(
            crate::engine::dump_state(first.engine())?,
            crate::engine::dump_state(second.engine())?
        );
        assert_eq!(
            super::dump_optimizer_state(&first)?,
            super::dump_optimizer_state(&second)?
        );
        assert_eq!(
            first.generation_ledger_payload(),
            second.generation_ledger_payload()
        );
    }
    Ok(())
}

fn parallel_step(
    state: &mut crate::BurnTrainingState,
    loss: LossIdentity,
    ordinal: u64,
) -> Result<(Vec<u32>, u32), Box<dyn Error>> {
    let input_shape = TensorShape::new(&[192, 192])?;
    let output_shape = TensorShape::new(&[192, 2])?;
    let class_shape = TensorShape::new(&[192])?;
    let input = (0..192 * 192)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.125)
        .collect::<Vec<_>>();
    let targets = (0..384)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.25)
        .collect::<Vec<_>>();
    let classes = (0..192).map(|i| (i % 2) as u32).collect::<Vec<_>>();
    let target = match loss {
        LossIdentity::MeanSquaredError => BurnGraphTarget::MeanSquaredError {
            shape: &output_shape,
            values: &targets,
        },
        LossIdentity::SoftmaxCrossEntropy => BurnGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &classes,
        },
    };
    let batch = format!("cpu-parallel-{ordinal}");
    let prediction = state.forward(&input_shape, &input, &batch)?;
    let words = prediction
        .output_values()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let candidate = state.prepare_training_step(&prediction, &target, &batch)?;
    let loss = candidate.loss().to_bits();
    state.adopt_training_step(candidate)?;
    Ok((words, loss))
}

#[test]
fn should_reuse_parameter_artifact_and_reject_foreign_generation_when_dumping_optimizer_state()
-> Result<(), Box<dyn Error>> {
    // Given: two live CPU training states with distinct parameter generations.
    let configuration = crate::test_support::with_execution(
        crate::test_support::training_configuration_with_loss(
            OptimizerVariant::AdamW32,
            LossIdentity::MeanSquaredError,
        )?,
        &execution("bf16"),
    )?;
    let bytes = configuration.serialize()?;
    let second_configuration = kamerton_configuration::AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &kamerton_configuration::configuration_sha256(&bytes),
    )?;
    let first_engine = initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x21)?,
    )?;
    let second_engine = initialize_cpu_unregistered(
        &second_configuration,
        &crate::test_support::initialization_input(0x22)?,
    )?;
    let first_state = crate::test_support::training_state(configuration, first_engine)?;
    let second_state = crate::test_support::training_state(second_configuration, second_engine)?;
    let first_parameters = crate::engine::dump_state(first_state.engine())?;
    let second_parameters = crate::engine::dump_state(second_state.engine())?;

    // When: optimizer dump reuses the matching parameter artifact or receives a foreign artifact.
    let _ = crate::transfer_observation::take();
    let reused = super::optimizer_dump::dump_optimizer_state_with_parameter_artifact(
        &first_state,
        first_parameters.artifact(),
    )?;
    let reused_transfers = crate::transfer_observation::take();
    let standalone = super::dump_optimizer_state(&first_state)?;
    let standalone_transfers = crate::transfer_observation::take();
    let foreign = super::optimizer_dump::dump_optimizer_state_with_parameter_artifact(
        &first_state,
        second_parameters.artifact(),
    );

    // Then: reused dump matches standalone bit-for-bit without re-dumping parameters, and foreign fails.
    assert_eq!(reused, standalone);
    assert_eq!(reused_transfers.parameters, 0);
    assert_eq!(standalone_transfers.parameters, 1);
    assert_eq!(
        reused.state_tensorpack_sha256(),
        kamerton_cryptography::sha256_hex(reused.state_tensorpack_bytes())
    );
    assert_eq!(
        reused.neuron_reset_ledger_sha256(),
        kamerton_cryptography::sha256_hex(reused.neuron_reset_ledger_bytes())
    );
    assert!(matches!(
        foreign,
        Err(super::BurnOptimizerStateDumpError::AuthorityChanged)
    ));
    Ok(())
}
