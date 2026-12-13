//! Physical and route-refusal proofs for rust_burn optimizer allocation.

use std::{error::Error, fmt};

use burn::tensor::TensorData;
use kamerton_configuration::{AdmittedConfiguration, configuration_sha256};
use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::*;
use crate::backend_adapter::BurnOptimizerAdapterError;
use crate::engine::{initialize, initialize_rocm_unregistered};
use crate::optimizer::{OptimizerMomentState, OptimizerStateTensor, create_state};

#[test]
fn should_refuse_host_engine_before_optimizer_device_allocation() -> Result<(), Box<dyn Error>> {
    // Given: a complete parameter generation owned by rust_burn's retained host route.
    let configuration = admit(&crate::test_support::golden::read_current_golden_artifact(
        std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
        "2a",
        "fp32",
        "configuration",
    )?)?;
    let engine = initialize(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;

    // When: the ROCm optimizer adapter is requested for that owner.
    let observed = BurnOptimizerContext::new(&engine);

    // Then: it refuses before any device allocation or synchronization.
    assert!(matches!(
        observed,
        Err(BurnOptimizerAdapterError::WrongRuntimeRoute)
    ));
    Ok(())
}

#[test]
fn should_initialize_every_resident_adamw32_state_tensor_on_rocm() -> Result<(), Box<dyn Error>> {
    // Given: one physical rust_burn parameter generation and exact AdamW32 configuration authority.
    let configuration = crate::test_support::with_execution(
        admit(&crate::test_support::golden::read_current_golden_artifact(
            std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
            "2a",
            "fp32",
            "configuration",
        )?)?,
        &crate::process::test_admitted_execution(),
    )?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let context = BurnOptimizerContext::new(&engine)?;

    // When: the optimizer constructs and synchronizes the complete resident state.
    let state = create_state(&configuration, &context, &context)?;

    // Then: every moment is fp32 positive zero and every age/root value is exact.
    assert_eq!(
        state.parameter_states().len(),
        engine.parameter_registry().len()
    );
    for parameter in state.parameter_states() {
        assert_binary32_zero(parameter.first_moment())?;
        assert_binary32_zero(parameter.second_moment())?;
    }
    assert_binary32_fill(state.cohort_ages().first_beta_product(), 1.0)?;
    assert_binary32_fill(state.cohort_ages().second_beta_product(), 1.0)?;
    assert_unsigned64_zero(state.cohort_ages().update_count())?;
    Ok(())
}

#[test]
fn should_initialize_every_resident_hybrid_q8_state_tensor_on_rocm() -> Result<(), Box<dyn Error>> {
    // Given: one physical generation under the exact hybrid blockwise-q8 configuration.
    let configuration = crate::test_support::with_execution(
        admit(&crate::test_support::golden::read_current_golden_artifact(
            std::path::Path::new(crate::test_support::REPOSITORY_ROOT),
            "3",
            "bf16",
            "configuration",
        )?)?,
        &crate::process::test_admitted_execution(),
    )?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let context = BurnOptimizerContext::new(&engine)?;

    // When: rust_burn creates its complete typed resident optimizer state.
    let state = create_state(&configuration, &context, &context)?;

    // Then: each representation uses its exact shared fresh-state encoding.
    let mut q8_count = 0_usize;
    for parameter in state.parameter_states() {
        for moment in [parameter.first_moment(), parameter.second_moment()] {
            match moment {
                OptimizerMomentState::Binary32(tensor) => assert_binary32_fill(tensor, 0.0)?,
                OptimizerMomentState::BlockwiseQ8(q8) => {
                    q8_count = q8_count.saturating_add(1);
                    assert_unsigned8_fill(q8.moment_code(), q8.moment_kind().zero_code())?;
                    assert_binary32_fill(q8.moment_scale(), 0.0)?;
                    assert_eq!(
                        q8.codebook_payload_sha256(),
                        match q8.moment_kind() {
                            BlockwiseQ8MomentKind::First => {
                                kamerton_dtypes::SIGNED_Q8_CODEBOOK_SHA256
                            }
                            BlockwiseQ8MomentKind::Second => {
                                kamerton_dtypes::UNSIGNED_Q8_CODEBOOK_SHA256
                            }
                        }
                    );
                }
            }
        }
    }
    assert!(q8_count > 0);
    assert_binary32_fill(state.cohort_ages().first_beta_product(), 1.0)?;
    assert_binary32_fill(state.cohort_ages().second_beta_product(), 1.0)?;
    assert_unsigned64_zero(state.cohort_ages().update_count())?;
    Ok(())
}

fn assert_binary32_zero(
    moment: &OptimizerMomentState<BurnOptimizerAllocation>,
) -> Result<(), Box<dyn Error>> {
    let tensor = moment.binary32().ok_or("expected binary32 moment")?;
    assert_binary32_fill(tensor, 0.0)
}

fn assert_binary32_fill(
    state: &OptimizerStateTensor<BurnOptimizerAllocation>,
    expected: f32,
) -> Result<(), Box<dyn Error>> {
    let data = match &state.allocation().tensor {
        BurnOptimizerTensor::Binary32RankOne(tensor) => tensor.clone().try_into_data()?,
        BurnOptimizerTensor::Binary32RankTwo(tensor) => tensor.clone().try_into_data()?,
        BurnOptimizerTensor::Unsigned8RankTwo(_) | BurnOptimizerTensor::Unsigned64Scalar(_) => {
            return Err("expected binary32 optimizer allocation".into());
        }
    };
    assert_shape_and_fill(state, &data, expected.to_bits(), |value: &f32| {
        value.to_bits()
    })
}

fn assert_unsigned8_fill(
    state: &OptimizerStateTensor<BurnOptimizerAllocation>,
    expected: u8,
) -> Result<(), Box<dyn Error>> {
    let data = match &state.allocation().tensor {
        BurnOptimizerTensor::Unsigned8RankTwo(tensor) => tensor.clone().try_into_data()?,
        BurnOptimizerTensor::Binary32RankOne(_)
        | BurnOptimizerTensor::Binary32RankTwo(_)
        | BurnOptimizerTensor::Unsigned64Scalar(_) => {
            return Err("expected unsigned8 optimizer allocation".into());
        }
    };
    assert_shape_and_fill(state, &data, expected, |value: &u8| *value)
}

fn assert_unsigned64_zero(
    state: &OptimizerStateTensor<BurnOptimizerAllocation>,
) -> Result<(), Box<dyn Error>> {
    let data = match &state.allocation().tensor {
        BurnOptimizerTensor::Unsigned64Scalar(tensor) => tensor.clone().try_into_data()?,
        BurnOptimizerTensor::Binary32RankOne(_)
        | BurnOptimizerTensor::Binary32RankTwo(_)
        | BurnOptimizerTensor::Unsigned8RankTwo(_) => {
            return Err("expected unsigned64 optimizer allocation".into());
        }
    };
    assert!(state.descriptor().shape().dimensions().is_empty());
    assert!(data.shape().iter().copied().eq([1]));
    let values = data.as_slice::<u64>()?;
    assert_eq!(values, &[0]);
    Ok(())
}

fn assert_shape_and_fill<Value: burn::tensor::Element, Comparable: Eq + fmt::Debug>(
    state: &OptimizerStateTensor<BurnOptimizerAllocation>,
    data: &TensorData,
    expected: Comparable,
    comparable: impl Fn(&Value) -> Comparable,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        data.shape()
            .iter()
            .copied()
            .map(|value| value as u64)
            .collect::<Vec<_>>(),
        state.descriptor().shape().dimensions()
    );
    let values = data.as_slice::<Value>()?;
    assert_eq!(
        values.len() as u64,
        state.descriptor().shape().element_count()
    );
    assert!(values.iter().all(|value| comparable(value) == expected));
    Ok(())
}

fn admit(bytes: &[u8]) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let digest = configuration_sha256(bytes);
    Ok(AdmittedConfiguration::admit(
        bytes,
        u64::try_from(bytes.len())?,
        &digest,
    )?)
}
