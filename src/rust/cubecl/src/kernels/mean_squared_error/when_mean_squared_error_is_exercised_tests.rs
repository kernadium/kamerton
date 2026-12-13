//! Focused host-boundary and CPU-runtime tests for CubeCL mean squared error.

#[path = "when_mean_squared_error_is_exercised_tests/reference_tests.rs"]
mod reference_tests;
use reference_tests as reference;

use std::error::Error;

use super::*;
use reference::{MeanSquaredErrorReferenceCase, assert_reference, scalar_reference};

#[test]
fn should_borrow_host_buffers_when_mean_squared_error_requests_are_constructed()
-> Result<(), Box<dyn Error>> {
    // Given: one shared shape and exact prediction and target buffers.
    let shape = TensorShape::new(&[1, 2, 1])?;
    let prediction = [1.0_f32, 3.0];
    let target = [0.0_f32, 1.0];

    // When: both host-only mean-squared-error requests are constructed.
    let forward = MeanSquaredErrorForwardHostRequest::new(&shape, &prediction, &target)?;
    let backward = MeanSquaredErrorBackwardHostRequest::new(&shape, &prediction, &target, -0.5)?;

    // Then: buffers and shape remain borrowed while the scalar seed is retained by value.
    assert!(core::ptr::eq(forward.shape(), &shape));
    assert!(core::ptr::eq(forward.prediction(), prediction.as_slice()));
    assert!(core::ptr::eq(forward.target(), target.as_slice()));
    assert!(core::ptr::eq(backward.shape(), &shape));
    assert!(core::ptr::eq(backward.prediction(), prediction.as_slice()));
    assert!(core::ptr::eq(backward.target(), target.as_slice()));
    assert_eq!(backward.loss_gradient().to_bits(), (-0.5_f32).to_bits());
    Ok(())
}

#[test]
fn should_refuse_target_when_mean_squared_error_extent_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: a two-element shared shape and one-element target.
    let shape = TensorShape::new(&[1, 2])?;

    // When: mean-squared-error forward validates both borrowed extents.
    let observed = MeanSquaredErrorForwardHostRequest::new(&shape, &[1.0, 2.0], &[0.0]);

    // Then: the target mismatch is rejected before upload.
    assert_eq!(
        observed,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::Target,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_values_when_mean_squared_error_host_input_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: one nonfinite target and one nonfinite scalar upstream derivative.
    let shape = TensorShape::new(&[1])?;

    // When: forward and backward validate their distinct host boundaries.
    let forward = MeanSquaredErrorForwardHostRequest::new(&shape, &[1.0], &[f32::NAN]);
    let backward = MeanSquaredErrorBackwardHostRequest::new(&shape, &[1.0], &[0.0], f32::INFINITY);

    // Then: each exact tensor role and index is rejected before CubeCL executes.
    assert_eq!(
        forward,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::Target,
            index: 0,
        })
    );
    assert_eq!(
        backward,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::LossGradient,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_preserve_shape_when_each_supported_mean_squared_error_rank_executes()
-> Result<(), Box<dyn Error>> {
    // Given: one-element shapes covering every shared rank from zero through eight.

    // When: each shape executes forward and backward through the CPU runtime.
    for rank in 0..=TensorShape::MAXIMUM_RANK {
        let dimensions = vec![1_u64; rank];
        let shape = TensorShape::new(&dimensions)?;
        let forward_request = MeanSquaredErrorForwardHostRequest::new(&shape, &[2.0], &[1.0])?;
        let backward_request =
            MeanSquaredErrorBackwardHostRequest::new(&shape, &[2.0], &[1.0], 0.25)?;
        let forward = execute_mean_squared_error_forward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            forward_request,
        )?;
        let backward = execute_mean_squared_error_backward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            backward_request,
        )?;

        // Then: rank-zero metadata works and every output retains the exact cloned input shape.
        assert_eq!(forward.loss(), 1.0, "rank {rank} loss");
        assert_eq!(backward.prediction_gradient(), [0.5].as_slice());
        assert_eq!(forward.input_shape(), &shape);
        assert_eq!(backward.shape(), &shape);
        assert!(!core::ptr::eq(forward.input_shape(), &shape));
        assert!(!core::ptr::eq(backward.shape(), &shape));
    }
    Ok(())
}

#[test]
fn should_match_scalar_reference_when_multiple_mean_squared_error_cases_execute()
-> Result<(), Box<dyn Error>> {
    // Given: scalar, vector, and rank-three fixtures with arbitrary upstream derivatives.
    let cases = [
        MeanSquaredErrorReferenceCase {
            case_id: "rank_zero",
            dimensions: &[],
            prediction: &[3.0],
            target: &[1.0],
            loss_gradient: -0.5,
        },
        MeanSquaredErrorReferenceCase {
            case_id: "rank_one",
            dimensions: &[4],
            prediction: &[1.0, 3.0, -1.0, 1.0],
            target: &[0.0, 1.0, 1.0, 1.0],
            loss_gradient: 0.5,
        },
        MeanSquaredErrorReferenceCase {
            case_id: "rank_three",
            dimensions: &[2, 1, 2],
            prediction: &[0.0, 2.0, -2.0, 4.0],
            target: &[1.0, 0.0, -1.0, 2.0],
            loss_gradient: -1.5,
        },
    ];

    // When: CubeCL and an independent scalar reference evaluate every case twice.
    for case in cases {
        let shape = TensorShape::new(case.dimensions)?;
        let forward_request =
            MeanSquaredErrorForwardHostRequest::new(&shape, case.prediction, case.target)?;
        let backward_request = MeanSquaredErrorBackwardHostRequest::new(
            &shape,
            case.prediction,
            case.target,
            case.loss_gradient,
        )?;
        let forward = execute_mean_squared_error_forward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            forward_request,
        )?;
        let repeated_forward = execute_mean_squared_error_forward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            forward_request,
        )?;
        let backward = execute_mean_squared_error_backward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            backward_request,
        )?;
        let repeated_backward = execute_mean_squared_error_backward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            backward_request,
        )?;
        let expected = scalar_reference(case);

        // Then: exact bits, repeatability, and fresh ownership all match the reference.
        assert_eq!(forward, repeated_forward, "{}:forward repeat", case.case_id);
        assert_eq!(
            backward, repeated_backward,
            "{}:backward repeat",
            case.case_id
        );
        assert_reference(case, &shape, &forward, &backward, &expected);
    }
    Ok(())
}

#[test]
fn should_execute_backward_without_forward_when_host_probe_reuploads_inputs()
-> Result<(), Box<dyn Error>> {
    // Given: explicit prediction and target values with no preceding forward invocation.
    let shape = TensorShape::new(&[2])?;
    let request = MeanSquaredErrorBackwardHostRequest::new(&shape, &[1.0, 3.0], &[0.0, 1.0], 0.5)?;

    // When: the isolated backward host probe uploads those explicit values.
    let observed = execute_mean_squared_error_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    )?;

    // Then: it evaluates honestly without claiming graph-owned cache authentication or consumption.
    assert_eq!(observed.prediction_gradient(), [0.5, 1.0].as_slice());
    Ok(())
}

#[test]
fn should_reject_difference_when_mean_squared_error_subtraction_overflows()
-> Result<(), Box<dyn Error>> {
    // Given: finite prediction and target whose stored difference overflows.
    let shape = TensorShape::new(&[1])?;
    let request = MeanSquaredErrorForwardHostRequest::new(&shape, &[f32::MAX], &[-f32::MAX])?;

    // When: the difference launch is synchronized and checked.
    let observed = execute_mean_squared_error_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    );

    // Then: nonfinite difference state is quarantined before squaring.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::MeanSquaredErrorDifference,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_reject_square_when_mean_squared_error_product_overflows() -> Result<(), Box<dyn Error>> {
    // Given: a finite stored difference whose square exceeds binary32.
    let shape = TensorShape::new(&[1])?;
    let request = MeanSquaredErrorForwardHostRequest::new(&shape, &[2.0e19], &[0.0])?;

    // When: the squared-difference launch is synchronized and checked.
    let observed = execute_mean_squared_error_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    );

    // Then: the first overflowing square is quarantined before reduction.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::MeanSquaredErrorSquaredDifference,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_reject_loss_when_mean_squared_error_accumulation_overflows() -> Result<(), Box<dyn Error>>
{
    // Given: four finite squared errors whose ascending sum overflows.
    let shape = TensorShape::new(&[4])?;
    let request = MeanSquaredErrorForwardHostRequest::new(&shape, &[1.0e19; 4], &[0.0; 4])?;

    // When: a fixed tree sums before division and stores the loss.
    let observed = execute_mean_squared_error_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    );

    // Then: the nonfinite rank-zero loss is quarantined before publication.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::MeanSquaredErrorLoss,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_reject_local_gradient_when_mean_squared_error_factor_overflows()
-> Result<(), Box<dyn Error>> {
    // Given: a finite scalar error whose multiplication by two overflows.
    let shape = TensorShape::new(&[])?;
    let request = MeanSquaredErrorBackwardHostRequest::new(&shape, &[f32::MAX], &[0.0], 0.0)?;

    // When: the local derivative is stored before the zero upstream scalar is applied.
    let observed = execute_mean_squared_error_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        request,
    );

    // Then: zero cannot hide the nonfinite local gradient.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::MeanSquaredErrorLocalPredictionGradient,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_allow_clean_followup_when_mean_squared_error_gradient_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: a finite local derivative whose upstream scalar product overflows.
    let shape = TensorShape::new(&[])?;
    let bad_request = MeanSquaredErrorBackwardHostRequest::new(&shape, &[1.0], &[0.0], f32::MAX)?;
    let bad = execute_mean_squared_error_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        bad_request,
    );

    // When: an independent clean request executes after the rejected gradient.
    let clean_request = MeanSquaredErrorBackwardHostRequest::new(&shape, &[1.0], &[0.0], 0.5)?;
    let clean = execute_mean_squared_error_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        clean_request,
    )?;

    // Then: the bad output is quarantined and no state contaminates the clean result.
    assert_eq!(
        bad,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::MeanSquaredErrorPredictionGradient,
            index: 0,
        })
    );
    assert_eq!(clean.prediction_gradient(), [1.0].as_slice());
    Ok(())
}
