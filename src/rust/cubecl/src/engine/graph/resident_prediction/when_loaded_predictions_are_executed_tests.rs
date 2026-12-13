//! CPU-runtime controls for actual loaded weights, ordinary arithmetic and native completions.

use super::*;
use crate::engine::{forward, test_support};
use kamerton_configuration::{LossIdentity, WorkloadConfiguration};
use kamerton_contracts::v1::TensorShape;
use std::error::Error;

#[rstest::rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_match_ordinary_outputs_without_repreparing_or_retaining_backward_authority(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: independent ordinary and prediction owners, including a biased head.
    let configuration = configuration(bf16)?;
    let shape = TensorShape::new(&[1, 1])?;
    let mut owner = owner(&configuration)?;
    let prepared = owner.prepared_parameter_count();
    let projections = 2 + 3 * configuration.model_configuration().block_count() as u64;
    // When: distinct input batches cycle repeatedly through the same prepared generation.
    for (ordinal, input) in [2.0, -2.0, 2.0, -2.0].into_iter().enumerate() {
        let mut ordinary = test_support::fixed_engine(&configuration, 0.5, None)?;
        let expected = forward(
            &mut ordinary,
            WorkloadConfiguration::new(1, None)?,
            &shape,
            &[input],
            "ordinary-control",
        )?;
        let preparations = forward::parameters::preparation_count();
        let actual = owner.predict(&shape, &[input], "resident-control")?;
        assert_eq!(forward::parameters::preparation_count(), preparations);
        // Then: exact ordinary stores and actual native completion counts agree.
        assert_eq!(actual.output_values(), expected.output_values());
        assert_eq!(actual.output_shape(), expected.output_shape());
        assert_eq!(owner.completed_forward_count(), ordinal as u64 + 1);
        assert_eq!(
            owner.completed_projection_count(),
            projections * (ordinal as u64 + 1)
        );
        assert_eq!(owner.prepared_parameter_count(), prepared);
        assert!(owner.engine.activation_cache().is_none());
        assert!(owner.engine.forward_state.is_none());
    }
    Ok(())
}

#[rstest::rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_prepare_bias_for_atomic_adoption_and_preserve_the_owner_when_replacement_refuses(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: one loaded biased generation and a distinct replacement.
    let configuration = configuration(bf16)?;
    let shape = TensorShape::new(&[1, 1])?;
    let mut owner = owner(&configuration)?;
    let first = owner
        .predict(&shape, &[2.0], "before-adopt")?
        .output_values()[0];
    let before = owner.parameter_generation_id().clone();
    // When: a new bias generation is adopted, its prepared values must replace the old bias.
    owner.adopt(test_support::fixed_engine(&configuration, -0.5, None)?)?;
    assert_ne!(owner.parameter_generation_id(), &before);
    let adopted = owner
        .predict(&shape, &[2.0], "after-adopt")?
        .output_values()[0];
    assert_ne!(adopted.to_bits(), first.to_bits());
    let mut expected = test_support::fixed_engine(&configuration, -0.5, None)?;
    assert_eq!(
        adopted.to_bits(),
        forward(
            &mut expected,
            WorkloadConfiguration::new(1, None)?,
            &shape,
            &[2.0],
            "independent-control"
        )?
        .output_values()[0]
            .to_bits()
    );
    let mut invalid = test_support::fixed_engine(&configuration, 4.0, None)?;
    let _outstanding = forward(
        &mut invalid,
        WorkloadConfiguration::new(1, None)?,
        &shape,
        &[2.0],
        "outstanding-control",
    )?;
    assert!(owner.adopt(invalid).is_err());
    // Then: failed adoption and invalid input cannot publish a prediction or replace the model.
    let completed = owner.completed_forward_count();
    assert!(owner.predict(&shape, &[f32::NAN], "invalid-input").is_err());
    assert_eq!(owner.completed_forward_count(), completed);
    assert_eq!(
        owner
            .predict(&shape, &[2.0], "preserved-control")?
            .output_values()[0]
            .to_bits(),
        adopted.to_bits()
    );
    Ok(())
}

#[rstest::rstest]
#[case::fp32(false)]
#[case::bf16(true)]
fn should_read_every_status_check_once_when_a_loaded_prediction_executes(
    #[case] bf16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a loaded owner whose parameter stores were prepared and checked at load.
    let configuration = configuration(bf16)?;
    let shape = TensorShape::new(&[1, 1])?;
    let mut owner = owner(&configuration)?;
    crate::graph_support::take_status_reads();

    // When: two predictions execute.
    owner.predict(&shape, &[2.0], "status-first")?;
    owner.predict(&shape, &[-2.0], "status-second")?;

    // Then: each pass waited for all its checks once, not once per operator.
    assert_eq!(crate::graph_support::take_status_reads(), 2);
    Ok(())
}

#[test]
fn should_refuse_loss_bearing_prediction_lifetimes() -> Result<(), Box<dyn Error>> {
    // Given: graph-only weights, but a workload requesting backward/loss authority.
    let configuration = configuration(false)?;
    // When: the loaded prediction owner is constructed.
    let observed = CubeClResidentPredictionOwner::new(
        test_support::fixed_engine(&configuration, 0.5, None)?,
        WorkloadConfiguration::new(1, Some(LossIdentity::MeanSquaredError))?,
    );
    // Then: the constructor refuses rather than turning prediction into training.
    assert!(observed.is_err());
    Ok(())
}

#[test]
fn should_refuse_a_missing_prepared_operand_instead_of_silently_repreparing()
-> Result<(), Box<dyn Error>> {
    // Given: a deliberately damaged private cache, independent of reported call counts.
    let configuration = configuration(true)?;
    let shape = TensorShape::new(&[1, 1])?;
    let mut owner = owner(&configuration)?;
    owner.prepared.remove_operand("output_projection.bias");
    let preparations = forward::parameters::preparation_count();
    // When: a real forward reaches the required bias operand.
    assert!(
        owner
            .predict(&shape, &[2.0], "missing-bias-control")
            .is_err()
    );
    // Then: it refuses without output completion or fallback parameter preparation.
    assert_eq!(owner.completed_forward_count(), 0);
    assert_eq!(forward::parameters::preparation_count(), preparations);
    Ok(())
}

fn owner(
    configuration: &kamerton_configuration::AdmittedConfiguration,
) -> Result<CubeClResidentPredictionOwner, Box<dyn Error>> {
    Ok(CubeClResidentPredictionOwner::new(
        test_support::fixed_engine(configuration, 0.5, None)?,
        WorkloadConfiguration::new(1, None)?,
    )?)
}

fn configuration(
    bf16: bool,
) -> Result<kamerton_configuration::AdmittedConfiguration, Box<dyn Error>> {
    if bf16 {
        test_support::bfloat16_configuration_with_loss(
            1,
            1,
            1,
            1,
            1,
            true,
            LossIdentity::MeanSquaredError,
        )
    } else {
        test_support::configuration(1, 1, 1, 1, 1, true)
    }
}
