//! Actual tensor-program freeze controls on explicit Flex host storage, not a ROCm claim.

use super::super::{AdamProgramInput, OptimizerStepScalars, apply_adamw};
use super::advance_ages_selected;
use burn::tensor::{DType, Tensor, TensorData, Transaction};
use std::error::Error;

pub(super) fn scalars() -> Result<OptimizerStepScalars, Box<dyn Error>> {
    use kamerton_configuration::{parse_configuration, validate_configuration};
    let bytes = crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "2a",
        "fp32",
        "configuration",
    )?;
    let configuration = validate_configuration(parse_configuration(
        &bytes,
        bytes.len() as u64,
        &kamerton_configuration::configuration_sha256(&bytes),
    )?)?;
    Ok(OptimizerStepScalars::new(
        configuration
            .optimizer_configuration()
            .ok_or("optimizer absent")?,
    ))
}

fn vector(values: &[f32]) -> Tensor<1> {
    Tensor::from_data(
        TensorData::new(values.to_vec(), [values.len()]),
        (&burn::tensor::Device::flex(), DType::F32),
    )
}

#[test]
fn should_keep_the_retained_all_active_adamw_known_answer_on_host() -> Result<(), Box<dyn Error>> {
    // Given: a test-only host storage double and the retained AdamW scalars.
    let device = burn::tensor::Device::flex();
    let scalars = scalars()?;
    // When: the actual device program executes the retained all-active known answer.
    let observed = super::super::when_adamw32_step_is_applied_tests::assert_adamw32_known_answer_on(
        &device, scalars,
    );
    // Then: the helper's exact retained-bit assertions must all succeed.
    observed
}

#[test]
fn should_preserve_frozen_logical_state_and_resume_retained_age() -> Result<(), Box<dyn Error>> {
    // Given: one freshly reset frozen cohort and one resumed active cohort at transaction count 7.
    let scalars = scalars()?;
    let active = vector(&[0.0, 1.0]);
    let count = Tensor::from_data(
        TensorData::new(vec![7_u64], [1]),
        (&burn::tensor::Device::flex(), DType::U64),
    );
    let ages = advance_ages_selected(
        vector(&[1.0, 0.81]),
        vector(&[1.0, 0.998001]),
        count,
        7,
        scalars,
        Some(active.clone()),
    );
    let next = apply_adamw(
        AdamProgramInput {
            active: Some(active),
            parameter: vector(&[-0.0, 1.0]),
            gradient: vector(&[4.0, 0.5]),
            current_first: vector(&[-0.0, 0.2]),
            current_second: vector(&[0.0, 0.3]),
            next_first_products: ages.first_beta_product.clone(),
            next_second_products: ages.second_beta_product.clone(),
        },
        scalars,
        true,
    );
    let resumed = advance_ages_selected(
        ages.first_beta_product,
        ages.second_beta_product,
        ages.update_count.clone(),
        8,
        scalars,
        Some(vector(&[1.0, 1.0])),
    );
    // When: both transitions execute, including the previously frozen cohort's first resumed update.
    let data = Transaction::default()
        .register(next.parameter)
        .register(next.first_moment)
        .register(next.second_moment)
        .register(next.status)
        .register(ages.update_count)
        .register(resumed.first_beta_product)
        .register(resumed.update_count)
        .try_execute()?;
    // Then: frozen values retain exact bits, count advances once per apply and unfreeze does not catch up.
    assert_eq!(
        data[0].as_slice::<f32>()?[0].to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(
        data[1].as_slice::<f32>()?[0].to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(data[2].as_slice::<f32>()?[0].to_bits(), 0);
    assert!(crate::backend_adapter::read_device_status(&data[3])?);
    assert_eq!(data[4].as_slice::<u64>()?, &[8]);
    assert_eq!(
        data[5].as_slice::<f32>()?[0].to_bits(),
        scalars.beta_one().to_bits()
    );
    assert_eq!(data[6].as_slice::<u64>()?, &[9]);
    Ok(())
}

#[test]
fn should_advance_only_receipt_when_every_cohort_is_frozen() -> Result<(), Box<dyn Error>> {
    // Given: a noninitial transaction receipt, independently retained products and moments.
    let scalars = scalars()?;
    let count = Tensor::from_data(
        TensorData::new(vec![12_u64], [1]),
        (&burn::tensor::Device::flex(), DType::U64),
    );
    let ages = advance_ages_selected(
        vector(&[0.81]),
        vector(&[0.998001]),
        count,
        12,
        scalars,
        Some(vector(&[0.0])),
    );
    let next = apply_adamw(
        AdamProgramInput {
            active: Some(vector(&[0.0])),
            parameter: vector(&[2.0]),
            gradient: vector(&[100.0]),
            current_first: vector(&[0.2]),
            current_second: vector(&[0.3]),
            next_first_products: ages.first_beta_product.clone(),
            next_second_products: ages.second_beta_product.clone(),
        },
        scalars,
        true,
    );
    // When: an all-frozen apply executes through the same tensor program.
    let data = Transaction::default()
        .register(next.parameter)
        .register(next.first_moment)
        .register(next.second_moment)
        .register(ages.first_beta_product)
        .register(ages.second_beta_product)
        .register(ages.update_count)
        .register(next.status)
        .try_execute()?;
    // Then: all logical payloads are bit-identical; only the receipt advances.
    for (index, expected) in [2.0_f32, 0.2, 0.3, 0.81, 0.998001].into_iter().enumerate() {
        assert_eq!(
            data[index].as_slice::<f32>()?[0].to_bits(),
            expected.to_bits()
        );
    }
    assert_eq!(data[5].as_slice::<u64>()?, &[13]);
    assert!(crate::backend_adapter::read_device_status(&data[6])?);
    Ok(())
}
