//! Shared direct tensor-conversion contract assertions for Burn and CubeCL unit tests.

use std::fmt::Debug;

use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_dtypes::{
    ScalarConversionRoute, TensorConversionHostRequest, TensorConversionResult,
    TensorConversionValues,
};

use crate::host_boundary::HostBoundaryRole;
use crate::tensor_conversion::{TargetTensorConversionErrorMap, TensorConversionTarget};

use super::conversions::{bf16_bits, fp32_bits};

/// Function-pointer signature for an engine's direct tensor-conversion entry point.
pub type DirectConvertFn<Target, Bf16> = fn(
    TensorConversionHostRequest<'_, TargetTensorConversionErrorMap<Target>>,
) -> Result<
    TensorConversionResult<Bf16>,
    <<Target as TensorConversionTarget>::Role as HostBoundaryRole>::Error,
>;

fn binary32_values<Bf16>(result: &TensorConversionResult<Bf16>) -> Option<&[f32]> {
    match result.values() {
        TensorConversionValues::Binary32(values) => Some(values),
        TensorConversionValues::BFloat16(_values) => None,
    }
}

fn bfloat16_values<Bf16>(result: &TensorConversionResult<Bf16>) -> Option<&[Bf16]> {
    match result.values() {
        TensorConversionValues::BFloat16(values) => Some(values),
        TensorConversionValues::Binary32(_values) => None,
    }
}

/// Verifies that a direct tensor-conversion request borrows its shape and source storage verbatim.
///
/// # Panics
///
/// Panics if shape construction, request validation, or borrowed pointer identity fails.
pub fn assert_tensor_conversion_borrows_source<Target>()
where
    Target: TensorConversionTarget,
    <Target::Role as HostBoundaryRole>::Error: Debug,
{
    let shape_result = TensorShape::new(&[2]);
    assert!(shape_result.is_ok(), "test shape [2] must be valid");
    let Ok(shape) = shape_result else {
        return;
    };
    let source = [1.0_f64, -2.0];
    let route = ScalarConversionRoute::Binary64ToBinary32DirectRneV1;
    let request_result = TensorConversionHostRequest::<TargetTensorConversionErrorMap<Target>>::new(
        &shape, &source, route,
    );
    assert!(request_result.is_ok(), "valid conversion request failed");
    let Ok(request) = request_result else {
        return;
    };
    assert!(core::ptr::eq(request.shape(), &shape));
    assert!(core::ptr::eq(request.source(), source.as_slice()));
    assert_eq!(request.route(), route);
    assert_eq!(route.identifier(), "fp64_to_fp32_direct_rne_v1");
}

/// Verifies that short and nonfinite binary64 sources produce exact engine boundary refusals.
///
/// # Panics
///
/// Panics if shape construction fails or returned refusals differ from `Target`'s boundary mapping.
pub fn assert_tensor_conversion_refuses_invalid_source<Target>()
where
    Target: TensorConversionTarget + Debug + PartialEq,
    <Target::Role as HostBoundaryRole>::Error: Debug + PartialEq,
{
    let shape_result = TensorShape::new(&[2]);
    assert!(shape_result.is_ok(), "test shape [2] must be valid");
    let Ok(shape) = shape_result else {
        return;
    };
    let short = [1.0_f64];
    let nonfinite = [1.0_f64, f64::NAN];
    let route = ScalarConversionRoute::Binary64ToBFloat16DirectRneV1;
    let extent = TensorConversionHostRequest::<TargetTensorConversionErrorMap<Target>>::new(
        &shape, &short, route,
    );
    let value = TensorConversionHostRequest::<TargetTensorConversionErrorMap<Target>>::new(
        &shape, &nonfinite, route,
    );
    assert_eq!(
        extent,
        Err(Target::SOURCE_ROLE.element_count_mismatch(2, 1))
    );
    assert_eq!(value, Err(Target::SOURCE_ROLE.non_finite_host_input(1)));
}

/// Verifies frozen direct-RNE bit answers, metadata, and zero materialization on both routes.
///
/// # Panics
///
/// Panics if request validation, conversion, or any frozen bit or metadata assertion fails.
pub fn assert_tensor_conversion_matches_frozen_bits<Target, Bf16>(
    convert: DirectConvertFn<Target, Bf16>,
    bf16_to_bits: fn(Bf16) -> u16,
) where
    Target: TensorConversionTarget,
    <Target::Role as HostBoundaryRole>::Error: Debug,
    Bf16: Copy,
{
    let shape_result = TensorShape::new(&[2]);
    assert!(shape_result.is_ok(), "test shape [2] must be valid");
    let Ok(shape) = shape_result else {
        return;
    };
    let source = [
        f64::from_bits(0x3FF0_0000_1000_0000),
        f64::from_bits(0x3FF0_1000_0800_0000),
    ];
    let binary32_request =
        TensorConversionHostRequest::<TargetTensorConversionErrorMap<Target>>::new(
            &shape,
            &source,
            ScalarConversionRoute::Binary64ToBinary32DirectRneV1,
        );
    let bfloat16_request =
        TensorConversionHostRequest::<TargetTensorConversionErrorMap<Target>>::new(
            &shape,
            &source,
            ScalarConversionRoute::Binary64ToBFloat16DirectRneV1,
        );
    assert!(binary32_request.is_ok() && bfloat16_request.is_ok());
    let (Ok(binary32_request), Ok(bfloat16_request)) = (binary32_request, bfloat16_request) else {
        return;
    };
    let (binary32, bfloat16) = (convert(binary32_request), convert(bfloat16_request));
    assert!(binary32.is_ok() && bfloat16.is_ok());
    let (Ok(binary32), Ok(bfloat16)) = (binary32, bfloat16) else {
        return;
    };
    assert_eq!(
        binary32_values(&binary32).map(fp32_bits),
        Some(vec![0x3F80_0000, 0x3F80_8000])
    );
    assert_eq!(
        bfloat16_values(&bfloat16).map(|values| bf16_bits(values, bf16_to_bits)),
        Some(vec![0x3F80, 0x3F81])
    );
    assert_eq!(binary32.shape(), &shape);
    assert_eq!(bfloat16.shape(), &shape);
    assert_eq!(binary32.values().data_type(), ElementDataType::Binary32);
    assert_eq!(bfloat16.values().data_type(), ElementDataType::BFloat16);
    assert_eq!(
        binary32.executed_route(),
        ScalarConversionRoute::Binary64ToBinary32DirectRneV1
    );
    assert_eq!(
        bfloat16.executed_route(),
        ScalarConversionRoute::Binary64ToBFloat16DirectRneV1
    );
    assert_eq!(
        bfloat16.executed_route().identifier(),
        "fp64_to_bf16_direct_rne_v1"
    );
    assert_eq!(TensorConversionResult::<Bf16>::materialization_count(), 0);
}

/// Verifies repeated direct conversions allocate independent storage and preserve source bits.
///
/// # Panics
///
/// Panics if repeated conversions fail, alias buffers, or mutate borrowed source storage.
pub fn assert_tensor_conversion_returns_fresh_storage<Target, Bf16>(
    convert: DirectConvertFn<Target, Bf16>,
) where
    Target: TensorConversionTarget + Copy,
    <Target::Role as HostBoundaryRole>::Error: Debug,
{
    let shape_result = TensorShape::new(&[2]);
    assert!(shape_result.is_ok(), "test shape [2] must be valid");
    let Ok(shape) = shape_result else {
        return;
    };
    let source = [1.0_f64, -0.0];
    let source_bits = source.map(f64::to_bits);
    let request_result = TensorConversionHostRequest::<TargetTensorConversionErrorMap<Target>>::new(
        &shape,
        &source,
        ScalarConversionRoute::Binary64ToBinary32DirectRneV1,
    );
    assert!(request_result.is_ok(), "valid conversion request failed");
    let Ok(request) = request_result else {
        return;
    };
    let (first_result, second_result) = (convert(request), convert(request));
    assert!(first_result.is_ok() && second_result.is_ok());
    let (Ok(first), Ok(second)) = (first_result, second_result) else {
        return;
    };
    let (first_opt, second_opt) = (binary32_values(&first), binary32_values(&second));
    assert!(first_opt.is_some() && second_opt.is_some());
    let (Some(first_values), Some(second_values)) = (first_opt, second_opt) else {
        return;
    };
    assert_eq!(fp32_bits(first_values), fp32_bits(second_values));
    assert_ne!(first_values.as_ptr(), second_values.as_ptr());
    assert!(!core::ptr::eq(first.shape(), &shape));
    assert!(!core::ptr::eq(second.shape(), &shape));
    assert_eq!(source.map(f64::to_bits), source_bits);
}

/// Verifies late bfloat16 overflow returns only the exact engine refusal without partial values.
///
/// # Panics
///
/// Panics if shape construction fails or late overflow does not match `Target`'s refusal.
pub fn assert_tensor_conversion_refuses_late_overflow<Target, Bf16>(
    convert: DirectConvertFn<Target, Bf16>,
) where
    Target: TensorConversionTarget,
    <Target::Role as HostBoundaryRole>::Error: Debug + PartialEq,
    Bf16: Debug + PartialEq,
{
    let shape_result = TensorShape::new(&[2]);
    assert!(shape_result.is_ok(), "test shape [2] must be valid");
    let Ok(shape) = shape_result else {
        return;
    };
    let source = [1.0_f64, f64::from_bits(0x47EF_F000_0000_0000)];
    let route = ScalarConversionRoute::Binary64ToBFloat16DirectRneV1;
    let request_result = TensorConversionHostRequest::<TargetTensorConversionErrorMap<Target>>::new(
        &shape, &source, route,
    );
    assert!(request_result.is_ok(), "overflow-witness request failed");
    let Ok(request) = request_result else {
        return;
    };
    assert_eq!(
        convert(request),
        Err(Target::non_finite_materialized(Target::RESULT_STAGE, 1))
    );
}
