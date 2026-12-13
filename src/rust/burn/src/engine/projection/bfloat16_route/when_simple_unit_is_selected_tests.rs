//! Host selector/type controls and one explicitly named HIP captured-layout regression.

use super::*;
use cubek::cubecl::ir::{ElemType, FloatKind};

#[rstest::rstest]
#[case::hip_bf16_store(true, DType::BF16, DType::BF16, DType::BF16, true)]
#[case::hip_fp32_master_gradient(true, DType::BF16, DType::BF16, DType::F32, true)]
#[case::hip_fp32_default(true, DType::F32, DType::F32, DType::F32, false)]
#[case::hip_mixed_operands_are_not_reinterpreted(true, DType::BF16, DType::F32, DType::F32, false)]
#[case::non_hip_bf16_default(false, DType::BF16, DType::BF16, DType::BF16, false)]
fn should_select_only_hip_bf16_operands_without_changing_the_output_store(
    #[case] hip_device: bool,
    #[case] left: DType,
    #[case] right: DType,
    #[case] output: DType,
    #[case] simple_unit: bool,
) {
    // Given: independent literal route/type expectations, including an FP32-output BF16 adjoint.
    let expected_route = if simple_unit {
        "cubek_multilevel_simple_unit_non_matrix"
    } else {
        "burn_cubecl_library_default"
    };
    // When: the exact production selector and upstream global-type derivation execute on host values.
    let route = selected_route(hip_device, left, right, Bfloat16Route::ExactWiring);
    let elements = elements_for(left, right, output);
    // Then: only HIP BF16 inputs specialize; inputs/stores keep their declared types and accumulators FP32.
    assert_eq!(route, expected_route);
    assert_eq!(elements.lhs_global, dtype_to_storage_type(left));
    assert_eq!(elements.rhs_global, dtype_to_storage_type(right));
    assert_eq!(elements.acc_global, dtype_to_storage_type(output));
    assert_eq!(elements.acc_register, ElemType::Float(FloatKind::F32));
    assert_eq!(elements.acc_stage, ElemType::Float(FloatKind::F32));
}

#[test]
fn should_cancel_exact_captured_bf16_head_operands_before_any_following_operation()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the exact captured BF16 head operands and plain-provider wiring route.
    // When: execute the captured projection; this does not substitute for matrix acceptance.
    let words = captured_layout(Bfloat16Route::ExactWiring, false)?;
    // Then: the independently captured cancellation expectation is exactly zero.
    assert_eq!(words, [0_u16; 8]);
    Ok(())
}

#[test]
fn should_select_manual_matrix_by_default_without_enabling_a_global_test_override() {
    use super::super::ProjectionContext;
    // Given: independent production-default and exact-wiring contexts.
    let production = ProjectionContext::default();
    let wiring = ProjectionContext::exact_wiring();
    // When: inspect each context and the default provider route selectors.
    // Then: production remains manual matrix without a global test override.
    assert_eq!(production.route, Bfloat16Route::Matrix);
    assert_eq!(wiring.clone().route, Bfloat16Route::ExactWiring);
    assert_eq!(production.route, Bfloat16Route::Matrix);
    assert_eq!(Bfloat16Route::default(), Bfloat16Route::Matrix);
    assert_eq!(
        selected_route(true, DType::BF16, DType::BF16, Bfloat16Route::default()),
        "cubek_multilevel_simple_cyclic_mma"
    );
    assert_eq!(
        selected_route(true, DType::F32, DType::F32, Bfloat16Route::default()),
        "burn_cubecl_library_default"
    );
}

#[test]
fn should_match_only_the_published_model_prediction_for_gfx1151_cancellation()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: the chip-bound single-unit predicted value, established before this route test.
    // The split-pair extrapolation is intentionally NOT asserted: its behavior remains unexplained.
    // When: execute the matrix route after authenticating the observed gfx1151 identity.
    let words = captured_layout(Bfloat16Route::Matrix, true)?;
    // Then: compare only the published single-unit prediction, not the unexplained split-pair extrapolation.
    assert_eq!(words, [0xb200, 0, 0xb200, 0, 0xb200, 0, 0xb200, 0]);
    Ok(())
}

fn captured_layout(
    route: Bfloat16Route,
    require_gfx1151: bool,
) -> Result<Vec<u16>, Box<dyn std::error::Error>> {
    use burn::{backend::ops::FloatTensorOps, tensor::bf16};
    use burn_cubecl::{CubeBackend, cubecl::hip::compiler::HipBackend};

    use super::super::{OutputTypedMatmulBackend, ProjectionContext};

    // Given: the actual captured CE operands, not a fitted reference or a different route.
    let device = CubeDevice::Hip(Default::default());
    let client = device.client();
    if require_gfx1151
        && kamerton_contracts::v1::observed_target_suffix(
            &client.properties().identity.fingerprint,
            "hip-kernel_",
        ) != Some("gfx1151")
    {
        return Err("published-model witness requires observed gfx1151".into());
    }
    let left_words: [u16; 8] = [
        0xbe00, 0x3e00, 0xbe00, 0x3e00, 0xbe00, 0x3e00, 0x3e00, 0xbe00,
    ];
    let right_words: [u16; 16] = [0x3f80, 0, 0, 0, 0, 0, 0, 0, 0x3f80, 0, 0, 0, 0, 0, 0, 0];
    let left_bytes: Vec<u8> = left_words.into_iter().flat_map(u16::to_ne_bytes).collect();
    let right_bytes: Vec<u8> = right_words.into_iter().flat_map(u16::to_ne_bytes).collect();
    let left = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        [4, 2].into(),
        client.create_from_slice(&left_bytes),
        DType::BF16,
    );
    let mut right = CubeTensor::new_contiguous(
        client.clone(),
        device,
        [2, 2].into(),
        client.create_from_slice(&right_bytes),
        DType::BF16,
    );
    right.meta.strides_mut()[0] = 8;
    assert_eq!(&left.meta.strides()[..], &[2, 1]);
    assert_eq!(&right.meta.strides()[..], &[8, 1]);
    assert_eq!(HipBackend::default(), HipBackend::Cpp);
    eprintln!(
        "BURN_BF16_ROUTE compiler={:?} route={} lhs={:?} rhs={:?}",
        HipBackend::default(),
        selected_route(true, left.dtype, right.dtype, route),
        left.handle,
        right.handle
    );

    // When: the exact existing raw CubeBackend projection runs once, without Fusion/autodiff.
    let failures = ProjectionContext::for_route(route);
    let output = CubeBackend::output_typed_matmul(left, right, DType::BF16, failures.clone());
    assert_eq!(output.meta.shape().as_slice(), &[4, 2]);
    assert_eq!(output.dtype, DType::BF16);
    eprintln!(
        "BURN_BF16_ROUTE output_metadata={:?} output_handle={:?}",
        output.meta, output.handle
    );
    let data = burn_cubecl::cubecl::future::block_on(CubeBackend::float_into_data(output))?;
    let words: Vec<u16> = data
        .as_slice::<bf16>()?
        .iter()
        .map(|value| value.to_bits())
        .collect();
    eprintln!("BURN_BF16_ROUTE immediate_output_native_bits={words:x?}");

    assert_eq!(failures.detail(), None);
    Ok(words)
}
