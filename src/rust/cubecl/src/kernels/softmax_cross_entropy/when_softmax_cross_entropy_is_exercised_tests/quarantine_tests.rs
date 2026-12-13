//! Materialized finite-stage quarantine tests for softmax cross entropy.

use std::error::Error;

use super::super::*;
use crate::CubeClGraphStage;

#[test]
fn should_quarantine_nonfinite_shifted_logit_and_allow_clean_followup() -> Result<(), Box<dyn Error>>
{
    // Given: finite logits whose maximum subtraction overflows plus a clean request.
    let logits_shape = TensorShape::new(&[1, 2])?;
    let class_index_shape = TensorShape::new(&[1])?;
    let bad_request = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[f32::MAX, -f32::MAX],
        &class_index_shape,
        &[0],
    )?;
    let clean_request = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[0.0, 0.0],
        &class_index_shape,
        &[0],
    )?;

    // When: the overflowing shifted store is rejected before a clean execution.
    let bad = execute_softmax_cross_entropy_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        bad_request,
    );
    let clean = execute_softmax_cross_entropy_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        clean_request,
    )?;

    // Then: the exact stage is quarantined and does not contaminate the next result.
    assert_eq!(
        bad.err(),
        Some(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::SoftmaxShiftedLogit,
            index: 1,
        })
    );
    assert_eq!(clean.softmax_probability(), [0.5, 0.5].as_slice());
    Ok(())
}

#[test]
fn should_quarantine_nonfinite_softmax_cross_entropy_batch_reduction() -> Result<(), Box<dyn Error>>
{
    // Given: two finite row losses whose ascending batch sum exceeds binary32.
    let logits_shape = TensorShape::new(&[2, 2])?;
    let class_index_shape = TensorShape::new(&[2])?;
    let request = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[f32::MAX, 0.0, f32::MAX, 0.0],
        &class_index_shape,
        &[1, 1],
    )?;

    // When: the rank-zero mean-loss stage reads back after its ordered reduction.
    let observed = execute_softmax_cross_entropy_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    );

    // Then: the nonfinite scalar is quarantined before any result/cache publication.
    assert_eq!(
        observed.err(),
        Some(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::SoftmaxCrossEntropyLoss,
            index: 0,
        })
    );
    Ok(())
}
