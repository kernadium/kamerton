//! Focused host-boundary and CPU-runtime tests for CubeCL dense backward.

#[path = "when_dense_backward_is_exercised_tests/reference_tests.rs"]
mod reference_tests;
use reference_tests as reference;

use std::error::Error;

use super::*;
use reference::{DenseBackwardReferenceCase, assert_reference, scalar_reference};

#[test]
fn should_borrow_all_inputs_when_dense_backward_request_is_constructed()
-> Result<(), Box<dyn Error>> {
    // Given: one exact dense shape and three canonical row-major host buffers.
    let shape = DenseProjectionShape::new(2, 3, 4)?;
    let input = [0.0_f32; 6];
    let weight = [0.0_f32; 12];
    let result_gradient = [0.0_f32; 8];

    // When: the dense-backward request validates its complete boundary.
    let request = DenseBackwardHostRequest::new(&shape, &input, &weight, &result_gradient)?;

    // Then: shape and values remain borrowed without an ingress copy.
    assert!(core::ptr::eq(request.shape(), &shape));
    assert!(core::ptr::eq(request.input(), input.as_slice()));
    assert!(core::ptr::eq(request.weight(), weight.as_slice()));
    assert!(core::ptr::eq(
        request.result_gradient(),
        result_gradient.as_slice()
    ));
    Ok(())
}

#[test]
fn should_refuse_exact_role_when_dense_backward_extent_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: a scalar dense shape and one short buffer for each semantic input in turn.
    let shape = DenseProjectionShape::new(1, 1, 1)?;

    // When: each short extent reaches the host-only boundary.
    let input = DenseBackwardHostRequest::new(&shape, &[], &[1.0], &[1.0]);
    let weight = DenseBackwardHostRequest::new(&shape, &[1.0], &[], &[1.0]);
    let result_gradient = DenseBackwardHostRequest::new(&shape, &[1.0], &[1.0], &[]);

    // Then: the first exact semantic mismatch is reported before any upload.
    assert_eq!(
        input,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::DenseInput,
            expected: 1,
            actual: 0,
        })
    );
    assert_eq!(
        weight,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::DenseWeight,
            expected: 1,
            actual: 0,
        })
    );
    assert_eq!(
        result_gradient,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::ResultGradient,
            expected: 1,
            actual: 0,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_exact_role_when_dense_backward_host_value_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: a scalar shape with one nonfinite value in each input role in turn.
    let shape = DenseProjectionShape::new(1, 1, 1)?;

    // When: request construction validates finite host values in semantic order.
    let input = DenseBackwardHostRequest::new(&shape, &[f32::NAN], &[1.0], &[1.0]);
    let weight = DenseBackwardHostRequest::new(&shape, &[1.0], &[f32::INFINITY], &[1.0]);
    let result_gradient =
        DenseBackwardHostRequest::new(&shape, &[1.0], &[1.0], &[f32::NEG_INFINITY]);

    // Then: every failure identifies the exact role and canonical index.
    assert_eq!(
        input,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::DenseInput,
            index: 0,
        })
    );
    assert_eq!(
        weight,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::DenseWeight,
            index: 0,
        })
    );
    assert_eq!(
        result_gradient,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::ResultGradient,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_match_scalar_reference_when_rectangular_dense_backward_executes()
-> Result<(), Box<dyn Error>> {
    // Given: rectangular signed fixtures that exercise both reduction widths.
    let cases = [
        DenseBackwardReferenceCase {
            case_id: "two_by_three_by_two",
            batch_size: 2,
            input_width: 3,
            output_width: 2,
            input: &[1.0, -2.0, 0.5, 3.0, 0.0, -1.0],
            weight: &[2.0, -1.0, 0.25, -3.0, 0.5, 4.0],
            result_gradient: &[0.5, -2.0, 1.5, 3.0],
        },
        DenseBackwardReferenceCase {
            case_id: "three_by_one_by_four",
            batch_size: 3,
            input_width: 1,
            output_width: 4,
            input: &[2.0, -3.0, 0.75],
            weight: &[0.25, -2.0, 4.0, 1.5],
            result_gradient: &[
                1.0, 0.0, -1.0, 2.0, -0.5, 3.0, 0.25, -2.0, 4.0, -1.0, 0.5, 0.0,
            ],
        },
    ];

    // When: CubeCL and independent ascending scalar equations evaluate each case twice.
    for case in cases {
        let shape =
            DenseProjectionShape::new(case.batch_size, case.input_width, case.output_width)?;
        let request =
            DenseBackwardHostRequest::new(&shape, case.input, case.weight, case.result_gradient)?;
        let observed = execute_dense_backward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            request,
        )?;
        let repeated = execute_dense_backward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            request,
        )?;
        let expected = scalar_reference(case);

        // Then: exact bits, repeatability, semantic shapes, and fresh ownership agree.
        assert_eq!(observed, repeated, "{}:repeat", case.case_id);
        assert_reference(case, &shape, &observed, &expected);
    }
    Ok(())
}

#[test]
fn should_accumulate_ascending_when_dense_backward_sums_are_order_sensitive()
-> Result<(), Box<dyn Error>> {
    // Given: dot-product operands whose reverse traversal differs by one binary32 code point.
    let dot_left = values_from_bits(&[0xBEDC_6873, 0x3D52_6F1F, 0xBDF5_5AE6, 0x3EBB_25A9]);
    let dot_right = values_from_bits(&[0xBF0F_D694, 0x4125_5AB0, 0x3D55_1283, 0x3F69_1DF6]);
    let input_shape = DenseProjectionShape::new(1, 1, 4)?;
    let weight_shape = DenseProjectionShape::new(4, 1, 1)?;
    let bias_shape = DenseProjectionShape::new(4, 1, 1)?;

    // When: each owned work unit visits its contracted axis from index zero upward.
    let input_gradient = execute_dense_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        DenseBackwardHostRequest::new(&input_shape, &[0.0], &dot_right, &dot_left)?,
    )?;
    let weight_gradient = execute_dense_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        DenseBackwardHostRequest::new(&weight_shape, &dot_right, &[0.0], &dot_left)?,
    )?;
    let bias_gradient = execute_dense_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        DenseBackwardHostRequest::new(
            &bias_shape,
            &[0.0; 4],
            &[0.0],
            &[1.0e20, -1.0e20, 3.25, 0.0],
        )?,
    )?;

    // Then: input and weight dots keep the ascending code point, and bias retains 3.25.
    assert_eq!(input_gradient.input_gradient()[0].to_bits(), 0x3F8C_BA70);
    assert_eq!(weight_gradient.weight_gradient()[0].to_bits(), 0x3F8C_BA70);
    assert_eq!(
        bias_gradient.bias_gradient()[0].to_bits(),
        3.25_f32.to_bits()
    );
    Ok(())
}

#[test]
fn should_allow_clean_followup_when_each_dense_backward_gradient_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: finite inputs that overflow each stored gradient independently.
    let scalar = DenseProjectionShape::new(1, 1, 1)?;
    let batch_two = DenseProjectionShape::new(2, 1, 1)?;
    let bad_input = execute_dense_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        DenseBackwardHostRequest::new(&scalar, &[0.0], &[f32::MAX], &[2.0])?,
    );
    let bad_weight = execute_dense_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        DenseBackwardHostRequest::new(&scalar, &[f32::MAX], &[0.0], &[2.0])?,
    );
    let bad_bias = execute_dense_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        DenseBackwardHostRequest::new(&batch_two, &[0.0, 0.0], &[0.0], &[f32::MAX, f32::MAX])?,
    );

    // When: an independent clean request follows all rejected output paths.
    let clean = execute_dense_backward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        DenseBackwardHostRequest::new(&scalar, &[3.0], &[2.0], &[4.0])?,
    )?;

    // Then: each exact stage is quarantined and no state contaminates the clean result.
    assert_nonfinite_stage(bad_input, CubeClGraphStage::DenseInputGradient);
    assert_nonfinite_stage(bad_weight, CubeClGraphStage::DenseWeightGradient);
    assert_nonfinite_stage(bad_bias, CubeClGraphStage::DenseBiasGradient);
    assert_eq!(clean.input_gradient(), [8.0].as_slice());
    assert_eq!(clean.weight_gradient(), [12.0].as_slice());
    assert_eq!(clean.bias_gradient(), [4.0].as_slice());
    Ok(())
}

fn assert_nonfinite_stage(
    observed: Result<DenseBackwardResult, CubeClGraphError>,
    stage: CubeClGraphStage,
) {
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized { stage, index: 0 })
    );
}

fn values_from_bits(bits: &[u32]) -> Vec<f32> {
    bits.iter().copied().map(f32::from_bits).collect()
}
