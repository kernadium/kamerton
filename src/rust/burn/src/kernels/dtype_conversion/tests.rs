//! Focused boundary, ownership, and bit-KAT tests for Burn dtype conversion.

use std::error::Error;

use burn::tensor::bf16;

use kamerton_device_support::test_support::{
    assert_dtype_route_refused, bf16_bits as shared_bf16_bits, dtype_values_bfloat16,
    dtype_values_binary32, fp32_bits,
};

use super::*;

#[test]
fn should_borrow_source_when_dtype_conversion_request_is_constructed() -> Result<(), Box<dyn Error>>
{
    // Given: an exact canonical binary32 source and shared shape.
    let shape = TensorShape::new(&[2])?;
    let source = [1.0_f32, -2.0];

    // When: the frozen fp32-to-bf16 route is validated.
    let request = DTypeConversionHostRequest::new(
        &shape,
        DTypeConversionSource::Binary32(&source),
        ElementDataType::BFloat16,
    )?;

    // Then: shape and storage remain borrowed with exact dtype identities.
    assert!(core::ptr::eq(request.shape(), &shape));
    assert_eq!(request.destination(), ElementDataType::BFloat16);
    let DTypeConversionSource::Binary32(values) = request.source() else {
        return Err("unexpected source route".into());
    };
    assert!(core::ptr::eq(values, source.as_slice()));
    Ok(())
}

#[test]
fn should_refuse_destination_before_source_when_dtype_routes_are_unsupported()
-> Result<(), Box<dyn Error>> {
    // Given: a nonfinite bfloat16 source and unsupported destination identity.
    // When: destination authority is checked before source traversal.
    // Then: the exact destination refusal wins deterministically.
    assert_dtype_route_refused(
        bf16::from_bits,
        0x7FC1,
        ElementDataType::Binary64,
        |shape, source, destination| {
            DTypeConversionHostRequest::new(
                shape,
                DTypeConversionSource::BFloat16(source),
                destination,
            )
            .map(|_| ())
        },
        BurnGraphError::UnsupportedDestinationDataType {
            destination: ElementDataType::Binary64,
        },
    )
}

#[test]
fn should_refuse_source_when_bfloat16_targets_binary32() -> Result<(), Box<dyn Error>> {
    // Given: finite bfloat16 storage under the binary32 destination route.
    // When: source-route authority is checked after destination admission.
    // Then: the frozen one-way route table refuses widening explicitly.
    assert_dtype_route_refused(
        bf16::from_bits,
        0x3F80,
        ElementDataType::Binary32,
        |shape, source, destination| {
            DTypeConversionHostRequest::new(
                shape,
                DTypeConversionSource::BFloat16(source),
                destination,
            )
            .map(|_| ())
        },
        BurnGraphError::UnsupportedSourceDataType {
            source: ElementDataType::BFloat16,
            destination: ElementDataType::Binary32,
        },
    )
}

#[test]
fn should_refuse_source_when_dtype_conversion_extent_or_value_is_invalid()
-> Result<(), Box<dyn Error>> {
    // Given: one short source and one source with a late nonfinite value.
    let shape = TensorShape::new(&[2])?;
    let short = [1.0_f32];
    let nonfinite = [1.0_f32, f32::NAN];

    // When: each source reaches the exact host boundary.
    let extent = request(&shape, &short, ElementDataType::Binary32);
    let value = request(&shape, &nonfinite, ElementDataType::Binary32);

    // Then: exact extent and logical index are rejected before Burn owns storage.
    assert_eq!(
        extent,
        Err(BurnGraphError::ElementCountMismatch {
            role: BurnGraphTensorRole::DTypeConversionSource,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        value,
        Err(BurnGraphError::NonFiniteHostInput {
            role: BurnGraphTensorRole::DTypeConversionSource,
            index: 1,
        })
    );
    Ok(())
}

#[test]
fn should_accept_finite_edge_values_when_dtype_source_is_validated() {
    // Given: Burn's public dtype-finiteness validator and bfloat16 bit constructors.
    // When: signed zeros, minimum subnormals, and maximum finite values are validated.
    // Then: every exact finite representation is accepted without changing its retained bits.
    kamerton_device_support::test_support::assert_dtype_source_accepts_finite_edges(
        validate_finite,
        bf16::from_bits,
        bf16::to_bits,
    );
}

#[test]
fn should_refuse_first_nonfinite_when_dtype_source_is_validated() {
    // Given: the expected nonfinite refusal for index one on the dtype-conversion source role.
    let expected = BurnGraphError::NonFiniteHostInput {
        role: BurnGraphTensorRole::DTypeConversionSource,
        index: 1,
    };

    // When: the shared dtype-finiteness boundary examines binary32 and bfloat16 sources with nonfinite tails.
    // Then: each route reports the first nonfinite canonical element through the existing error.
    kamerton_device_support::test_support::assert_dtype_source_refuses_first_nonfinite(
        validate_finite,
        bf16::from_f32,
        bf16::from_bits,
        expected,
    );
}

#[test]
fn should_return_fresh_storage_when_equal_dtype_routes_execute() -> Result<(), Box<dyn Error>> {
    // Given: exact binary32 and bfloat16 storage including signed zero and subnormal values.
    let binary32 = [f32::from_bits(0x8000_0000), f32::from_bits(0x0000_0001)];
    let bfloat16 = [bf16::from_bits(0x8000), bf16::from_bits(0x0001)];
    let shape = TensorShape::new(&[2])?;
    let binary32_request = request(&shape, &binary32, ElementDataType::Binary32)?;
    let bfloat16_request = DTypeConversionHostRequest::new(
        &shape,
        DTypeConversionSource::BFloat16(&bfloat16),
        ElementDataType::BFloat16,
    )?;

    // When: each equal-dtype route executes twice through Burn-owned data.
    let first_binary32 = execute_dtype_conversion_unattested(binary32_request)?;
    let second_binary32 = execute_dtype_conversion_unattested(binary32_request)?;
    let first_bfloat16 = execute_dtype_conversion_unattested(bfloat16_request)?;
    let second_bfloat16 = execute_dtype_conversion_unattested(bfloat16_request)?;

    // Then: exact bits occupy independent fresh allocations on every execution.
    assert_eq!(first_binary32, second_binary32);
    assert_eq!(first_bfloat16, second_bfloat16);
    let first_fp32 = dtype_values_binary32(first_binary32.values()).ok_or("missing fp32 result")?;
    let second_fp32 =
        dtype_values_binary32(second_binary32.values()).ok_or("missing fp32 result")?;
    let first_bf16 = dtype_values_bfloat16(first_bfloat16.values()).ok_or("missing bf16 result")?;
    let second_bf16 =
        dtype_values_bfloat16(second_bfloat16.values()).ok_or("missing bf16 result")?;
    assert_eq!(fp32_bits(first_fp32), fp32_bits(&binary32));
    assert_eq!(bf16_bits(first_bf16), bf16_bits(&bfloat16));
    assert_ne!(first_fp32.as_ptr(), binary32.as_ptr());
    assert_ne!(first_bf16.as_ptr(), bfloat16.as_ptr());
    assert_ne!(first_fp32.as_ptr(), second_fp32.as_ptr());
    assert_ne!(first_bf16.as_ptr(), second_bf16.as_ptr());
    Ok(())
}

#[test]
fn should_match_frozen_bits_when_binary32_converts_to_bfloat16() -> Result<(), Box<dyn Error>> {
    // Given: signed zero, subnormal boundaries, and both even/odd RNE midpoint discriminators.
    let source = [
        f32::from_bits(0x8000_0000),
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x0001_0000),
        f32::from_bits(0x3F80_7FFF),
        f32::from_bits(0x3F80_8000),
        f32::from_bits(0x3F81_8000),
    ];
    let source_bits = fp32_bits(&source);
    let shape = TensorShape::new(&[source.len() as u64])?;
    let request = request(&shape, &source, ElementDataType::BFloat16)?;

    // When: Burn's TensorData conversion owns each bfloat16 destination store.
    let observed = execute_dtype_conversion_unattested(request)?;

    // Then: exact frozen output bits prove RNE and source storage remains unchanged.
    assert_eq!(
        bf16_bits(dtype_values_bfloat16(observed.values()).ok_or("missing bf16 result")?),
        [0x8000, 0x0000, 0x0001, 0x3F80, 0x3F80, 0x3F82]
    );
    assert_eq!(fp32_bits(&source), source_bits);
    assert_eq!(observed.values().data_type(), ElementDataType::BFloat16);
    Ok(())
}

#[test]
fn should_preserve_shape_when_each_supported_dtype_conversion_rank_executes()
-> Result<(), Box<dyn Error>> {
    // Given: one-element canonical storage at every shared rank from zero through eight.
    for rank in 0..=TensorShape::MAXIMUM_RANK {
        let dimensions = vec![1_u64; rank];
        let shape = TensorShape::new(&dimensions)?;
        let source = [rank as f32 + 1.0];
        let bfloat16_source = source.map(bf16::from_f32);
        let binary32_request = request(&shape, &source, ElementDataType::Binary32)?;
        let conversion_request = request(&shape, &source, ElementDataType::BFloat16)?;
        let bfloat16_request = DTypeConversionHostRequest::new(
            &shape,
            DTypeConversionSource::BFloat16(&bfloat16_source),
            ElementDataType::BFloat16,
        )?;

        // When: all three routes execute through Burn's dynamic TensorData shape.
        let binary32 = execute_dtype_conversion_unattested(binary32_request)?;
        let converted = execute_dtype_conversion_unattested(conversion_request)?;
        let copied = execute_dtype_conversion_unattested(bfloat16_request)?;

        // Then: exact rank metadata and values survive in fresh canonical storage.
        assert_eq!(binary32.shape(), &shape, "rank {rank}:fp32 shape");
        assert_eq!(converted.shape(), &shape, "rank {rank}:converted shape");
        assert_eq!(copied.shape(), &shape, "rank {rank}:bf16 shape");
        assert!(!core::ptr::eq(binary32.shape(), &shape));
        assert!(!core::ptr::eq(converted.shape(), &shape));
        assert!(!core::ptr::eq(copied.shape(), &shape));
        assert_eq!(
            fp32_bits(dtype_values_binary32(binary32.values()).ok_or("missing fp32 result")?),
            source.map(f32::to_bits)
        );
        let expected = bfloat16_source.map(bf16::to_bits);
        assert_eq!(
            bf16_bits(dtype_values_bfloat16(converted.values()).ok_or("missing converted result")?),
            expected
        );
        assert_eq!(
            bf16_bits(dtype_values_bfloat16(copied.values()).ok_or("missing copied result")?),
            expected
        );
    }
    Ok(())
}

#[test]
fn should_allow_clean_followup_when_dtype_conversion_result_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: finite binary32 storage that rounds beyond finite bfloat16 range.
    let shape = TensorShape::new(&[1])?;
    let bad_request = request(&shape, &[f32::MAX], ElementDataType::BFloat16)?;
    let bad = execute_dtype_conversion_unattested(bad_request);

    // When: an independent clean conversion follows the rejected result.
    let clean_request = request(&shape, &[1.0], ElementDataType::BFloat16)?;
    let clean = execute_dtype_conversion_unattested(clean_request)?;

    // Then: the bad output is quarantined and no state contaminates the clean result.
    assert_eq!(
        bad,
        Err(BurnGraphError::NonFiniteMaterialized {
            stage: BurnGraphStage::DTypeConversionResult,
            index: 0,
        })
    );
    assert_eq!(
        bf16_bits(dtype_values_bfloat16(clean.values()).ok_or("missing bf16 result")?),
        [0x3F80]
    );
    Ok(())
}

fn request<'storage>(
    shape: &'storage TensorShape,
    source: &'storage [f32],
    destination: ElementDataType,
) -> Result<DTypeConversionHostRequest<'storage>, BurnGraphError> {
    DTypeConversionHostRequest::new(shape, DTypeConversionSource::Binary32(source), destination)
}

fn bf16_bits(values: &[bf16]) -> Vec<u16> {
    shared_bf16_bits(values, bf16::to_bits)
}
