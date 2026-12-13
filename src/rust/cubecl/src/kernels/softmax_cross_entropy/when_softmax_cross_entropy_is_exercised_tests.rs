//! Focused host-boundary and CPU-runtime tests for CubeCL softmax cross entropy.

#[path = "when_softmax_cross_entropy_is_exercised_tests/log1p_accuracy_tests.rs"]
mod log1p_accuracy_tests;
#[path = "when_softmax_cross_entropy_is_exercised_tests/quarantine_tests.rs"]
mod quarantine_tests;
#[path = "when_softmax_cross_entropy_is_exercised_tests/reference_tests.rs"]
mod reference_tests;
use reference_tests as reference;

use std::error::Error;

use super::*;
use reference::{SoftmaxCrossEntropyReferenceCase, assert_reference, scalar_outcomes};

#[test]
fn should_borrow_host_buffers_when_softmax_cross_entropy_requests_are_constructed()
-> Result<(), Box<dyn Error>> {
    // Given: exact score, class-index, and scalar-gradient host inputs.
    let logits_shape = TensorShape::new(&[2, 2])?;
    let class_index_shape = TensorShape::new(&[2])?;
    let logits = [1.0_f32, -1.0, 0.5, 2.0];
    let class_index = [0_u32, 1];

    // When: both host-only request boundaries are constructed.
    let forward = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &logits,
        &class_index_shape,
        &class_index,
    )?;
    let backward =
        SoftmaxCrossEntropyBackwardHostRequest::new(&class_index_shape, &class_index, -0.75)?;

    // Then: tensor storage remains borrowed and the scalar is retained exactly by value.
    assert!(core::ptr::eq(forward.logits_shape(), &logits_shape));
    assert!(core::ptr::eq(forward.logits(), logits.as_slice()));
    assert!(core::ptr::eq(forward.class_index(), class_index.as_slice()));
    assert!(core::ptr::eq(
        backward.class_index(),
        class_index.as_slice()
    ));
    assert_eq!(backward.loss_gradient().to_bits(), (-0.75_f32).to_bits());
    Ok(())
}

#[test]
fn should_refuse_invalid_softmax_cross_entropy_ranks() -> Result<(), Box<dyn Error>> {
    // Given: either logits or class indices have the wrong rank.
    let rank_one_logits = TensorShape::new(&[2])?;
    let logits_shape = TensorShape::new(&[2, 2])?;
    let class_index_shape = TensorShape::new(&[2])?;
    let rank_two_class_index = TensorShape::new(&[1, 2])?;
    // When: each invalid shape crosses the typed host boundary.
    let logits_rank = SoftmaxCrossEntropyForwardHostRequest::new(
        &rank_one_logits,
        &[1.0, 2.0],
        &class_index_shape,
        &[0, 1],
    );
    let class_rank = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[1.0; 4],
        &rank_two_class_index,
        &[0, 1],
    );
    // Then: both refusals retain the role and expected/actual rank.
    assert_eq!(
        logits_rank,
        Err(CubeClGraphError::InvalidRank {
            role: CubeClGraphTensorRole::Logits,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        class_rank,
        Err(CubeClGraphError::InvalidRank {
            role: CubeClGraphTensorRole::ClassIndex,
            expected: 1,
            actual: 2,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_invalid_softmax_cross_entropy_extents() -> Result<(), Box<dyn Error>> {
    // Given: valid ranks but inconsistent batches or buffer extents.
    let logits_shape = TensorShape::new(&[2, 2])?;
    let class_index_shape = TensorShape::new(&[2])?;
    let short_class_index_shape = TensorShape::new(&[1])?;
    // When: each inconsistent extent crosses the typed host boundary.
    let batch_mismatch = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[1.0; 4],
        &short_class_index_shape,
        &[0],
    );
    let logits_extent = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[1.0; 3],
        &class_index_shape,
        &[0, 1],
    );
    let class_extent = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[1.0; 4],
        &class_index_shape,
        &[0],
    );
    // Then: the exact batch or element boundary is identified before execution.
    assert_eq!(
        batch_mismatch,
        Err(CubeClGraphError::SoftmaxBatchSizeMismatch {
            score_batch_size: 2,
            class_index_batch_size: 1,
        })
    );
    assert_eq!(
        logits_extent,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::Logits,
            expected: 4,
            actual: 3,
        })
    );
    assert_eq!(
        class_extent,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::ClassIndex,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_out_of_range_class_and_nonfinite_host_values() -> Result<(), Box<dyn Error>> {
    // Given: one two-class row and shape-correct host buffers.
    let logits_shape = TensorShape::new(&[1, 2])?;
    let class_index_shape = TensorShape::new(&[1])?;

    // When: class range, logits finiteness, and scalar-gradient finiteness are violated.
    let class_range = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[1.0, 2.0],
        &class_index_shape,
        &[2],
    );
    let logits_finite = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[1.0, f32::NAN],
        &class_index_shape,
        &[0],
    );
    let scalar_finite =
        SoftmaxCrossEntropyBackwardHostRequest::new(&class_index_shape, &[0], f32::INFINITY);

    // Then: validation stops before CubeCL receives any storage.
    assert_eq!(
        class_range,
        Err(CubeClGraphError::ClassIndexOutOfRange {
            batch_index: 0,
            class_index: 2,
            output_width: 2,
        })
    );
    assert_eq!(
        logits_finite,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::Logits,
            index: 1,
        })
    );
    assert_eq!(
        scalar_finite,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::LossGradient,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_match_scalar_reference_when_multiple_softmax_cross_entropy_cases_execute()
-> Result<(), Box<dyn Error>> {
    // Given: multiple row counts, widths, class positions, and arbitrary upstream derivatives.
    let cases = [
        SoftmaxCrossEntropyReferenceCase {
            case_id: "one_uniform_row",
            dimensions: [1, 3],
            logits: &[0.0, 0.0, 0.0],
            class_index: &[1],
            loss_gradient: -0.75,
        },
        SoftmaxCrossEntropyReferenceCase {
            case_id: "two_nonuniform_rows",
            dimensions: [2, 2],
            logits: &[1.0, -1.0, -0.5, 0.5],
            class_index: &[0, 1],
            loss_gradient: 2.0,
        },
        SoftmaxCrossEntropyReferenceCase {
            case_id: "two_rows_three_classes",
            dimensions: [2, 3],
            logits: &[2.0, 1.0, 0.0, -1.0, 0.0, 1.0],
            class_index: &[2, 0],
            loss_gradient: 0.25,
        },
    ];

    // When: CubeCL repeats each case and an independent scalar model enumerates legal tiny sums.
    for case in cases {
        assert_cpu_case(case)?;
    }
    // Then: the helper retains exact repeated bits, gradients and both unchanged inputs.
    Ok(())
}

fn assert_cpu_case(case: SoftmaxCrossEntropyReferenceCase<'_>) -> Result<(), Box<dyn Error>> {
    let logits_before: Vec<_> = case.logits.iter().map(|value| value.to_bits()).collect();
    let class_index_before = case.class_index.to_vec();
    let shape = TensorShape::new(&case.dimensions)?;
    let class_shape = TensorShape::new(&[case.dimensions[0]])?;
    let request = SoftmaxCrossEntropyForwardHostRequest::new(
        &shape,
        case.logits,
        &class_shape,
        case.class_index,
    )?;
    let mut forward = execute_softmax_cross_entropy_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    )?;
    let mut repeated_forward = execute_softmax_cross_entropy_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    )?;
    let backward_request = SoftmaxCrossEntropyBackwardHostRequest::new(
        &class_shape,
        case.class_index,
        case.loss_gradient,
    )?;
    let backward = execute_softmax_cross_entropy_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &mut forward,
        backward_request,
    )?;
    let repeated_backward = execute_softmax_cross_entropy_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &mut repeated_forward,
        backward_request,
    )?;
    let expected = scalar_outcomes(case)?;

    // Then: joint legal stored bits, exact repeatability, ownership and preservation all agree.
    assert_eq!(
        forward.loss().to_bits(),
        repeated_forward.loss().to_bits(),
        "{}:loss repeat",
        case.case_id
    );
    assert_eq!(
        forward.softmax_probability(),
        repeated_forward.softmax_probability(),
        "{}:probability repeat",
        case.case_id
    );
    assert_eq!(
        backward, repeated_backward,
        "{}:backward repeat",
        case.case_id
    );
    assert_eq!(
        case.logits
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        logits_before,
        "{}:logits preservation",
        case.case_id
    );
    assert_eq!(
        case.class_index, class_index_before,
        "{}:class-index preservation",
        case.case_id
    );
    assert_reference(case, &shape, &forward, &backward, &expected);
    Ok(())
}

#[test]
fn should_stabilize_softmax_before_exponentiation() -> Result<(), Box<dyn Error>> {
    // Given: the largest finite binary32 value repeated across one row.
    let logits_shape = TensorShape::new(&[1, 2])?;
    let class_index_shape = TensorShape::new(&[1])?;
    let request = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[f32::MAX, f32::MAX],
        &class_index_shape,
        &[0],
    )?;

    // When: the row maximum is stored before shifted exponentiation.
    let observed = execute_softmax_cross_entropy_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    )?;

    // Then: no direct exponential overflows and both probabilities are exactly one half.
    assert_eq!(observed.softmax_probability(), [0.5, 0.5].as_slice());
    assert_eq!(observed.loss().to_bits(), 2.0_f32.ln().to_bits());
    Ok(())
}

#[test]
fn should_divide_softmax_gradient_by_batch_and_apply_arbitrary_upstream_scalar()
-> Result<(), Box<dyn Error>> {
    // Given: two uniform two-class rows and a non-unit upstream derivative.
    let logits_shape = TensorShape::new(&[2, 2])?;
    let class_index_shape = TensorShape::new(&[2])?;
    let class_index = [0_u32, 1];
    let request = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[0.0; 4],
        &class_index_shape,
        &class_index,
    )?;
    let mut forward = execute_softmax_cross_entropy_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    )?;
    let backward_request =
        SoftmaxCrossEntropyBackwardHostRequest::new(&class_index_shape, &class_index, 2.0)?;

    // When: backward applies the batch mean and then the upstream scalar.
    let observed = execute_softmax_cross_entropy_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &mut forward,
        backward_request,
    )?;

    // Then: the denominator is batch size, not total score element count.
    assert_eq!(
        observed.logits_gradient(),
        [-0.5, 0.5, 0.5, -0.5].as_slice()
    );
    Ok(())
}

#[test]
fn should_consume_probability_only_after_successful_softmax_backward() -> Result<(), Box<dyn Error>>
{
    // Given: one retained probability, an out-of-range request, and a valid request.
    let logits_shape = TensorShape::new(&[1, 2])?;
    let class_index_shape = TensorShape::new(&[1])?;
    let forward_request = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[0.0, 0.0],
        &class_index_shape,
        &[0],
    )?;
    let mut forward = execute_softmax_cross_entropy_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        forward_request,
    )?;
    let invalid = SoftmaxCrossEntropyBackwardHostRequest::new(&class_index_shape, &[2], 1.0)?;
    let valid = SoftmaxCrossEntropyBackwardHostRequest::new(&class_index_shape, &[0], 1.0)?;

    // When: validation fails, then a valid backward succeeds, then reuse is attempted.
    let refused = execute_softmax_cross_entropy_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &mut forward,
        invalid,
    );
    assert!(forward.probability_is_available());
    let accepted = execute_softmax_cross_entropy_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &mut forward,
        valid,
    )?;
    let stale = execute_softmax_cross_entropy_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &mut forward,
        valid,
    );

    // Then: failure preserves state, success consumes it, and the next call is typed stale.
    assert_eq!(
        refused,
        Err(CubeClGraphError::ClassIndexOutOfRange {
            batch_index: 0,
            class_index: 2,
            output_width: 2,
        })
    );
    assert_eq!(accepted.logits_gradient(), [-0.5, 0.5].as_slice());
    assert!(!forward.probability_is_available());
    assert_eq!(
        stale,
        Err(CubeClGraphError::StaleOrMissingSoftmaxProbability)
    );
    Ok(())
}

#[test]
fn should_preserve_probability_when_softmax_backward_batch_does_not_match()
-> Result<(), Box<dyn Error>> {
    // Given: a two-row retained probability and a one-row backward class tensor.
    let logits_shape = TensorShape::new(&[2, 2])?;
    let forward_class_shape = TensorShape::new(&[2])?;
    let backward_class_shape = TensorShape::new(&[1])?;
    let request = SoftmaxCrossEntropyForwardHostRequest::new(
        &logits_shape,
        &[0.0; 4],
        &forward_class_shape,
        &[0, 1],
    )?;
    let mut forward = execute_softmax_cross_entropy_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    )?;
    let backward = SoftmaxCrossEntropyBackwardHostRequest::new(&backward_class_shape, &[0], 1.0)?;

    // When: backward compares request batch size with retained dimensions.
    let observed = execute_softmax_cross_entropy_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        &mut forward,
        backward,
    );

    // Then: the mismatch is typed and does not consume the retained probability.
    assert_eq!(
        observed,
        Err(CubeClGraphError::SoftmaxBatchSizeMismatch {
            score_batch_size: 2,
            class_index_batch_size: 1,
        })
    );
    assert!(forward.probability_is_available());
    Ok(())
}
