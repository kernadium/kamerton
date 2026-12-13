//! Focused host-boundary and CPU-runtime tests for the CubeCL RMSNorm probe.

#[path = "when_rms_norm_is_exercised_tests/reference_tests.rs"]
mod reference_tests;
use reference_tests as reference;

use std::error::Error;

use super::*;
use reference::{RmsReferenceCase, assert_reference, scalar_reference};

#[test]
fn should_borrow_host_buffers_when_rms_norm_request_is_constructed() -> Result<(), Box<dyn Error>> {
    // Given: one shared shape and exact host buffers.
    let shape = TensorShape::new(&[1, 2])?;
    let residual_stream = [3.0_f32, 4.0];
    let normalization_scale = [2.0_f32, -1.0];
    let result_gradient = [0.5_f32, -1.0];

    // When: the host-only RMSNorm request is constructed.
    let observed = RmsNormHostRequest::new(
        &shape,
        &residual_stream,
        &normalization_scale,
        3.5,
        &result_gradient,
    )?;

    // Then: every buffer and the shared shape remain borrowed without copying.
    assert!(core::ptr::eq(observed.shape(), &shape));
    assert!(core::ptr::eq(
        observed.residual_stream(),
        residual_stream.as_slice()
    ));
    assert!(core::ptr::eq(
        observed.normalization_scale(),
        normalization_scale.as_slice()
    ));
    assert!(core::ptr::eq(
        observed.result_gradient(),
        result_gradient.as_slice()
    ));
    Ok(())
}

#[test]
fn should_refuse_shape_when_rms_norm_rank_is_not_two() -> Result<(), Box<dyn Error>> {
    // Given: a shared rank-one shape.
    let shape = TensorShape::new(&[2])?;

    // When: RMSNorm binds its rank-two host contract.
    let observed = RmsNormHostRequest::new(&shape, &[1.0, 2.0], &[1.0, 1.0], 1.0, &[1.0, 1.0]);

    // Then: the semantic source role and exact rank are reported.
    assert_eq!(
        observed,
        Err(CubeClGraphError::InvalidRank {
            role: CubeClGraphTensorRole::ResidualStream,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_scale_when_rms_norm_extent_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: a two-wide shared shape and a one-element learned scale.
    let shape = TensorShape::new(&[1, 2])?;

    // When: RMSNorm validates every borrowed extent.
    let observed = RmsNormHostRequest::new(&shape, &[1.0, 2.0], &[1.0], 1.0, &[1.0, 1.0]);

    // Then: the learned-scale mismatch is rejected before upload.
    assert_eq!(
        observed,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::NormalizationScale,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_epsilon_when_rms_norm_value_is_not_positive() -> Result<(), Box<dyn Error>> {
    // Given: a shape-correct request with negative binary32 epsilon.
    let shape = TensorShape::new(&[1, 1])?;

    // When: the RMSNorm scalar boundary is validated.
    let observed = RmsNormHostRequest::new(&shape, &[1.0], &[1.0], -1.0, &[1.0]);

    // Then: the exact invalid representation is reported before upload.
    assert_eq!(
        observed,
        Err(CubeClGraphError::InvalidRmsEpsilon {
            value_bits: (-1.0_f32).to_bits(),
        })
    );
    Ok(())
}

#[test]
fn should_refuse_result_gradient_when_rms_norm_seed_is_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: a shape-correct request with one infinite upstream derivative.
    let shape = TensorShape::new(&[1, 1])?;

    // When: the RMSNorm host finite boundary is validated.
    let observed = RmsNormHostRequest::new(&shape, &[1.0], &[1.0], 1.0, &[f32::INFINITY]);

    // Then: the exact seed index is rejected before CubeCL executes.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::ResultGradient,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_match_scalar_reference_when_multiple_rms_norm_cases_execute() -> Result<(), Box<dyn Error>>
{
    // Given: two differently shaped exact fixtures with nonunit upstream derivatives.
    let cases = [
        RmsReferenceCase {
            case_id: "one_row_two_features",
            dimensions: [1, 2],
            residual_stream: &[3.0, 4.0],
            normalization_scale: &[2.0, -1.0],
            rms_epsilon: 3.5,
            result_gradient: &[0.5, -1.0],
        },
        RmsReferenceCase {
            case_id: "two_rows_one_feature",
            dimensions: [2, 1],
            residual_stream: &[3.0, -3.0],
            normalization_scale: &[2.0],
            rms_epsilon: 7.0,
            result_gradient: &[0.5, -1.5],
        },
    ];

    // When: CubeCL and an independent scalar derivative evaluate every case twice.
    for case in cases {
        let shape = TensorShape::new(&case.dimensions)?;
        let request = RmsNormHostRequest::new(
            &shape,
            case.residual_stream,
            case.normalization_scale,
            case.rms_epsilon,
            case.result_gradient,
        )?;
        let observed =
            execute_rms_norm_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), request)?;
        let repeated =
            execute_rms_norm_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), request)?;
        let expected = scalar_reference(case);

        // Then: each result is repeatable and every output matches the exact scalar fp32 bits.
        assert_eq!(observed, repeated, "{}:repeat", case.case_id);
        assert_reference(case, &shape, &observed, &expected);
    }
    Ok(())
}

#[test]
fn should_reject_mean_square_when_rms_norm_reduction_overflows() -> Result<(), Box<dyn Error>> {
    // Given: finite residual input whose square overflows its per-row statistic.
    let shape = TensorShape::new(&[1, 1])?;
    let request = RmsNormHostRequest::new(&shape, &[f32::MAX], &[1.0], 1.0, &[1.0])?;

    // When: the stored RMSNorm statistics are synchronized and checked.
    let observed =
        execute_rms_norm_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), request);

    // Then: the nonfinite mean square is quarantined before normalization.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::RmsMeanSquare,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_reject_root_argument_when_rms_norm_epsilon_addition_overflows()
-> Result<(), Box<dyn Error>> {
    // Given: a finite mean square and epsilon whose stored sum exceeds binary32.
    let shape = TensorShape::new(&[1, 1])?;
    let request = RmsNormHostRequest::new(&shape, &[1.0e19], &[1.0], f32::MAX, &[1.0])?;

    // When: all three stored row statistics are checked after their launch.
    let observed =
        execute_rms_norm_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), request);

    // Then: reciprocal zero cannot hide the nonfinite root argument.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::RmsRootArgument,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_reject_normalized_result_when_rms_norm_scale_product_overflows()
-> Result<(), Box<dyn Error>> {
    // Given: finite statistics whose gain-scaled first feature overflows.
    let shape = TensorShape::new(&[1, 4])?;
    let request = RmsNormHostRequest::new(
        &shape,
        &[2.0, 0.0, 0.0, 0.0],
        &[f32::MAX, 1.0, 1.0, 1.0],
        f32::MIN_POSITIVE,
        &[1.0; 4],
    )?;

    // When: the normalized output is synchronized and checked.
    let observed =
        execute_rms_norm_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), request);

    // Then: the first nonfinite normalized element is quarantined.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::RmsNormalized,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_allow_clean_followup_when_rms_norm_gradient_is_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: finite forward values whose reciprocal scaling overflows the residual gradient.
    let shape = TensorShape::new(&[1, 1])?;
    let bad_request = RmsNormHostRequest::new(&shape, &[0.0], &[f32::MAX], 0.25, &[1.0])?;
    let bad =
        execute_rms_norm_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), bad_request);

    // When: an independent clean request executes after the rejected gradient.
    let clean_request = RmsNormHostRequest::new(&shape, &[0.0], &[2.0], 4.0, &[0.5])?;
    let clean =
        execute_rms_norm_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), clean_request)?;

    // Then: the bad gradient is quarantined and no state contaminates the clean result.
    assert_eq!(
        bad,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::RmsResidualStreamGradient,
            index: 0,
        })
    );
    assert_eq!(clean.normalized(), [0.0].as_slice());
    assert_eq!(clean.residual_stream_gradient(), [0.5].as_slice());
    Ok(())
}
