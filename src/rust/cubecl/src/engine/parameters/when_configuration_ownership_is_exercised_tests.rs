//! Current model/workload and explicit initialization-source ownership on the host route.

use super::test_support::configuration;
use super::{CubeClParameterInitializationError, initialize};
use std::error::Error;

#[test]
fn should_refuse_workload_when_initialization_requires_only_model_and_seed()
-> Result<(), Box<dyn Error>> {
    // Given: a valid graph configuration that still carries an operation workload.
    let configuration = configuration(1, 1, 1, 1, 1, false)?;
    let seed = super::test_support::initialization_input(0)?;
    // When: initialize sees that forbidden workload before constructing a runtime client.
    let observed = initialize(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &configuration,
        &seed,
    );
    // Then: no engine owner is published and the current configuration boundary is explicit.
    assert!(matches!(
        observed,
        Err(CubeClParameterInitializationError::Configuration(
            kamerton_configuration::ConfigurationError::Semantic(
                "initialization requires null workload_configuration"
            )
        ))
    ));
    Ok(())
}

#[test]
fn should_bind_weights_to_authenticated_seed_when_model_configuration_is_unchanged()
-> Result<(), Box<dyn Error>> {
    // Given: one current model-only initialization configuration and two authenticated seeds.
    let configuration =
        super::test_support::initialization_configuration(&configuration(2, 2, 3, 1, 2, true)?)?;
    let before = configuration.serialize()?;
    let zero = super::test_support::initialization_input(0)?;
    let one = super::test_support::initialization_input(1)?;
    // When: the native owner initializes repeated and different explicit source seeds.
    let first = initialize(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &configuration,
        &zero,
    )?;
    let repeated = initialize(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &configuration,
        &zero,
    )?;
    let changed = initialize(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &configuration,
        &one,
    )?;
    // Then: seed changes weights, not the model/configuration identity, and repeat bytes are exact.
    assert_eq!(
        super::dump_state(&first)?.bytes(),
        super::dump_state(&repeated)?.bytes()
    );
    assert_ne!(
        super::dump_state(&first)?.bytes(),
        super::dump_state(&changed)?.bytes()
    );
    assert_eq!(first.model_configuration(), changed.model_configuration());
    assert_eq!(configuration.serialize()?, before);
    Ok(())
}

#[test]
fn should_retain_each_batch_and_loss_when_forward_reuses_one_model_owner()
-> Result<(), Box<dyn Error>> {
    use kamerton_configuration::{LossIdentity, WorkloadConfiguration};
    use kamerton_contracts::v1::TensorShape;
    // Given: one zero-valued model whose architecture is independent of batch and loss.
    let configuration = configuration(1, 1, 1, 1, 2, false)?;
    let mut engine = super::test_support::constant_engine(&configuration, 0.0, 0.0)?;
    let original_model = engine.model_configuration();
    let first = super::forward(
        &mut engine,
        WorkloadConfiguration::new(1, Some(LossIdentity::MeanSquaredError))?,
        &TensorShape::new(&[1, 1])?,
        &[0.0],
        "workload-mse",
    )?;
    let mse = super::backward(
        &mut engine,
        &first,
        &super::CubeClGraphTarget::MeanSquaredError {
            shape: &TensorShape::new(&[1, 2])?,
            values: &[0.0, 0.0],
        },
        "workload-mse",
    )?;
    // When: after consumption, a new two-row CE workload executes over the same parameters.
    let second = super::forward(
        &mut engine,
        WorkloadConfiguration::new(2, Some(LossIdentity::SoftmaxCrossEntropy))?,
        &TensorShape::new(&[2, 1])?,
        &[0.0, 0.0],
        "workload-ce",
    )?;
    let ce = super::backward(
        &mut engine,
        &second,
        &super::CubeClGraphTarget::SoftmaxCrossEntropy {
            shape: &TensorShape::new(&[2])?,
            class_index: &[0, 1],
        },
        "workload-ce",
    )?;
    // Then: exact workload-specific output shapes and scalar KATs coexist with one unchanged model.
    assert_eq!(first.output_shape().dimensions(), &[1, 2]);
    assert_eq!(second.output_shape().dimensions(), &[2, 2]);
    assert_eq!(mse.loss().to_bits(), 0.0_f32.to_bits());
    assert_eq!(ce.loss().to_bits(), 2.0_f32.ln().to_bits());
    assert_eq!(engine.model_configuration(), original_model);
    Ok(())
}
