//! Focused host-boundary and CPU-runtime tests for CubeCL dtype conversion.

#[path = "when_dtype_conversion_is_exercised_tests/support_tests.rs"]
mod support_tests;
use support_tests as support;

use std::error::Error;

use super::*;
use crate::CubeClGraphStage;
use support::{
    FixtureObservation, ViewFixtureKind, assert_fixture_result, canonical_strides, fixture,
};

#[test]
fn should_accept_finite_edge_values_when_dtype_source_is_validated() {
    // Given: CubeCL's public dtype-finiteness validator and bfloat16 bit constructors.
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
    let expected = CubeClGraphError::NonFiniteHostInput {
        role: CubeClGraphTensorRole::DTypeConversionSource,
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
fn should_refuse_destination_before_source_when_dtype_routes_are_unsupported()
-> Result<(), Box<dyn Error>> {
    // Given: a nonfinite bfloat16 source and an unsupported destination identity.
    // When: request construction authenticates destination authority first.
    // Then: destination refusal wins before source route, view, or finite traversal.
    kamerton_device_support::test_support::assert_dtype_route_refused(
        bf16::from_bits,
        0x7FC1,
        ElementDataType::Binary64,
        |shape, source, destination| {
            DTypeConversionHostRequest::new(
                shape,
                &[1],
                0,
                DTypeConversionSource::BFloat16(source),
                destination,
            )
            .map(|_| ())
        },
        CubeClGraphError::UnsupportedDestinationDataType {
            destination: ElementDataType::Binary64,
        },
    )
}

#[test]
fn should_refuse_source_when_bfloat16_targets_binary32() -> Result<(), Box<dyn Error>> {
    // Given: finite bfloat16 storage under the fp32 destination route.
    // When: source-route authority is checked after the destination is admitted.
    // Then: the frozen route table refuses bf16-to-fp32 explicitly.
    kamerton_device_support::test_support::assert_dtype_route_refused(
        bf16::from_bits,
        0x3F80,
        ElementDataType::Binary32,
        |shape, source, destination| {
            DTypeConversionHostRequest::new(
                shape,
                &[1],
                0,
                DTypeConversionSource::BFloat16(source),
                destination,
            )
            .map(|_| ())
        },
        CubeClGraphError::UnsupportedSourceDataType {
            source: ElementDataType::BFloat16,
            destination: ElementDataType::Binary32,
        },
    )
}

#[test]
fn should_refuse_view_when_dtype_conversion_descriptor_is_invalid() -> Result<(), Box<dyn Error>> {
    // Given: rank, stride, bounds, and overlap defects with otherwise finite fp32 storage.
    let shape = TensorShape::new(&[2, 2])?;
    let source = [1.0_f32; 4];
    let rank = request(&shape, &[1], 0, &source, ElementDataType::Binary32);
    let zero_stride = request(&shape, &[2, 0], 0, &source, ElementDataType::Binary32);
    let out_of_bounds = request(&shape, &[2, 1], 0, &source[..3], ElementDataType::Binary32);
    let overlapping = request(&shape, &[1, 1], 0, &source[..3], ElementDataType::Binary32);

    // When: deterministic descriptor validation evaluates each distinct invalid view.
    // Then: rank, stride, extent and overlap retain their exact typed refusals.
    assert_eq!(
        rank,
        Err(CubeClGraphError::InvalidRank {
            role: CubeClGraphTensorRole::DTypeConversionSource,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        zero_stride,
        Err(CubeClGraphError::ZeroViewStride { axis: 1 })
    );
    assert_eq!(
        out_of_bounds,
        Err(CubeClGraphError::ViewOutOfBounds {
            maximum_address: 3,
            storage_extent: 3,
        })
    );
    assert_eq!(overlapping, Err(CubeClGraphError::OverlappingViewElements));
    Ok(())
}

#[test]
fn should_execute_directly_when_each_dtype_conversion_view_class_is_admitted()
-> Result<(), Box<dyn Error>> {
    // Given: all four structural classes with nonfinite sentinels outside their logical views.
    let device = cubecl::Device::Cpu(cubecl::cpu::CpuDevice);
    let kinds = [
        ViewFixtureKind::Contiguous,
        ViewFixtureKind::Transposed,
        ViewFixtureKind::Offset,
        ViewFixtureKind::Strided,
    ];

    // When: every frozen route traverses every direct view twice through the CPU runtime.
    for kind in kinds {
        let fixture = fixture(kind);
        let shape = TensorShape::new(&[2, 3])?;
        let source_bits: Vec<_> = fixture.values.iter().map(|value| value.to_bits()).collect();
        let fp32_request = request(
            &shape,
            &fixture.strides,
            fixture.offset,
            &fixture.values,
            ElementDataType::Binary32,
        )?;
        let bf16_request = DTypeConversionHostRequest::new(
            &shape,
            &fixture.strides,
            fixture.offset,
            DTypeConversionSource::Binary32(&fixture.values),
            ElementDataType::BFloat16,
        )?;
        let bf16_storage: Vec<_> = fixture.values.iter().copied().map(bf16::from_f32).collect();
        let bfloat16_source_bits: Vec<_> =
            bf16_storage.iter().map(|value| value.to_bits()).collect();
        let bf16_copy_request = DTypeConversionHostRequest::new(
            &shape,
            &fixture.strides,
            fixture.offset,
            DTypeConversionSource::BFloat16(&bf16_storage),
            ElementDataType::BFloat16,
        )?;
        assert_eq!(fp32_request.view_class(), fixture.view_class);
        assert_eq!(bf16_request.view_class(), fixture.view_class);
        assert_eq!(bf16_copy_request.view_class(), fixture.view_class);
        let fp32 = execute_dtype_conversion_unattested(&device, fp32_request)?;
        let repeated_fp32 = execute_dtype_conversion_unattested(&device, fp32_request)?;
        let converted = execute_dtype_conversion_unattested(&device, bf16_request)?;
        let repeated_converted = execute_dtype_conversion_unattested(&device, bf16_request)?;
        let copied = execute_dtype_conversion_unattested(&device, bf16_copy_request)?;
        let repeated_copied = execute_dtype_conversion_unattested(&device, bf16_copy_request)?;

        // Then: logical row-major values, repeatability, shape, and fresh storage are exact.
        assert_eq!(fp32, repeated_fp32, "{kind:?}:fp32 repeat");
        assert_eq!(converted, repeated_converted, "{kind:?}:convert repeat");
        assert_eq!(copied, repeated_copied, "{kind:?}:bf16 repeat");
        let observed = FixtureObservation {
            shape: &shape,
            source: &fixture.values,
            source_bits: &source_bits,
            bfloat16_source: &bf16_storage,
            bfloat16_source_bits: &bfloat16_source_bits,
            binary32: &fp32,
            converted: &converted,
            copied: &copied,
        };
        assert_fixture_result(kind, &observed);
    }
    Ok(())
}

#[test]
fn should_preserve_shape_when_each_supported_dtype_conversion_rank_executes()
-> Result<(), Box<dyn Error>> {
    // Given: one-element canonical views at every shared-contract rank from zero through eight.
    let device = cubecl::Device::Cpu(cubecl::cpu::CpuDevice);
    for rank in 0..=TensorShape::MAXIMUM_RANK {
        let dimensions = vec![1_u64; rank];
        let shape = TensorShape::new(&dimensions)?;
        let strides = canonical_strides(&dimensions);
        let source = [rank as f32 + 1.0];
        let bfloat16_source = source.map(bf16::from_f32);
        let binary32_request = request(&shape, &strides, 0, &source, ElementDataType::Binary32)?;
        let conversion_request = request(&shape, &strides, 0, &source, ElementDataType::BFloat16)?;
        let bfloat16_request = DTypeConversionHostRequest::new(
            &shape,
            &strides,
            0,
            DTypeConversionSource::BFloat16(&bfloat16_source),
            ElementDataType::BFloat16,
        )?;

        // When: every frozen route carries dynamic-rank source metadata to the CubeCL kernel.
        let binary32 = execute_dtype_conversion_unattested(&device, binary32_request)?;
        let converted = execute_dtype_conversion_unattested(&device, conversion_request)?;
        let bfloat16 = execute_dtype_conversion_unattested(&device, bfloat16_request)?;

        // Then: rank-zero metadata and every higher boundary retain exact shapes and values.
        assert_eq!(binary32.shape(), &shape, "rank {rank}:fp32 shape");
        assert_eq!(converted.shape(), &shape, "rank {rank}:converted shape");
        assert_eq!(bfloat16.shape(), &shape, "rank {rank}:bf16 shape");
        assert!(!core::ptr::eq(binary32.shape(), &shape));
        assert!(!core::ptr::eq(converted.shape(), &shape));
        assert!(!core::ptr::eq(bfloat16.shape(), &shape));
        assert_eq!(
            fp32_bits(&binary32),
            Some(source.map(f32::to_bits).to_vec()),
            "rank {rank}:fp32 values"
        );
        let expected_bfloat16 = Some(bfloat16_source.map(bf16::to_bits).to_vec());
        assert_eq!(
            bfloat16_bits(&converted),
            expected_bfloat16,
            "rank {rank}:converted values"
        );
        assert_eq!(
            bfloat16_bits(&bfloat16),
            expected_bfloat16,
            "rank {rank}:bf16 values"
        );
    }
    Ok(())
}

#[test]
fn should_retain_signed_zero_and_subnormals_when_frozen_dtype_routes_execute()
-> Result<(), Box<dyn Error>> {
    // Given: exact fp32 and bfloat16 signed-zero, subnormal, and RNE discriminator bits.
    let fp32 = [
        f32::from_bits(0x8000_0000),
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x0001_0000),
        f32::from_bits(0x3F80_7FFF),
        f32::from_bits(0x3F80_8000),
        f32::from_bits(0x3F81_8000),
    ];
    let retained_bf16 = [
        bf16::from_bits(0x8000),
        bf16::from_bits(0x0001),
        bf16::from_bits(0x3F80),
        bf16::from_bits(0xBF80),
    ];
    let fp32_shape = TensorShape::new(&[fp32.len() as u64])?;
    let bf16_shape = TensorShape::new(&[retained_bf16.len() as u64])?;
    let device = cubecl::Device::Cpu(cubecl::cpu::CpuDevice);

    // When: equal-dtype copies and the native fp32-to-bf16 cast execute.
    let copied_fp32 = execute_dtype_conversion_unattested(
        &device,
        request(&fp32_shape, &[1], 0, &fp32, ElementDataType::Binary32)?,
    )?;
    let converted_bf16 = execute_dtype_conversion_unattested(
        &device,
        DTypeConversionHostRequest::new(
            &fp32_shape,
            &[1],
            0,
            DTypeConversionSource::Binary32(&fp32),
            ElementDataType::BFloat16,
        )?,
    )?;
    let copied_bf16 = execute_dtype_conversion_unattested(
        &device,
        DTypeConversionHostRequest::new(
            &bf16_shape,
            &[1],
            0,
            DTypeConversionSource::BFloat16(&retained_bf16),
            ElementDataType::BFloat16,
        )?,
    )?;

    // Then: exact stores preserve signs/subnormals and native RNE chooses even endpoints.
    assert_eq!(
        fp32_bits(&copied_fp32),
        Some(fp32.map(f32::to_bits).to_vec())
    );
    assert_eq!(
        bfloat16_bits(&copied_bf16),
        Some(retained_bf16.map(bf16::to_bits).to_vec())
    );
    assert_eq!(
        bfloat16_bits(&converted_bf16),
        Some(fp32.map(bf16::from_f32).map(bf16::to_bits).to_vec())
    );
    Ok(())
}

#[test]
fn should_reject_logical_value_when_dtype_conversion_source_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: a strided source whose late logical value is NaN and whose physical bits are retained.
    let shape = TensorShape::new(&[2])?;
    let source = [1.0_f32, 99.0, f32::NAN];
    let source_bits = source.map(f32::to_bits);

    // When: request construction traverses the logical view at addresses zero and two.
    let observed = request(&shape, &[2], 0, &source, ElementDataType::Binary32);

    // Then: logical index one is refused atomically and physical source bits remain unchanged.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::DTypeConversionSource,
            index: 1,
        })
    );
    assert_eq!(source.map(f32::to_bits), source_bits);
    Ok(())
}

#[test]
fn should_allow_clean_followup_when_dtype_conversion_result_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: finite fp32 maximum whose native bfloat16 destination store overflows.
    let device = cubecl::Device::Cpu(cubecl::cpu::CpuDevice);
    let shape = TensorShape::new(&[1])?;
    let bad_source = [f32::MAX];
    let bad_request = DTypeConversionHostRequest::new(
        &shape,
        &[1],
        0,
        DTypeConversionSource::Binary32(&bad_source),
        ElementDataType::BFloat16,
    )?;
    let bad = execute_dtype_conversion_unattested(&device, bad_request);

    // When: an independent finite conversion executes after the rejected destination.
    let clean_source = [1.0_f32];
    let clean_request = DTypeConversionHostRequest::new(
        &shape,
        &[1],
        0,
        DTypeConversionSource::Binary32(&clean_source),
        ElementDataType::BFloat16,
    )?;
    let clean = execute_dtype_conversion_unattested(&device, clean_request)?;

    // Then: the nonfinite result is quarantined and no state contaminates the clean request.
    assert_eq!(
        bad,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::DTypeConversionResult,
            index: 0,
        })
    );
    assert_eq!(bfloat16_bits(&clean), Some(vec![0x3F80]));
    Ok(())
}

fn request<'storage>(
    shape: &'storage TensorShape,
    strides: &[u64],
    offset: u64,
    source: &'storage [f32],
    destination: ElementDataType,
) -> Result<DTypeConversionHostRequest<'storage>, CubeClGraphError> {
    DTypeConversionHostRequest::new(
        shape,
        strides,
        offset,
        DTypeConversionSource::Binary32(source),
        destination,
    )
}

fn fp32_bits(result: &DTypeConversionResult) -> Option<Vec<u32>> {
    kamerton_device_support::test_support::dtype_values_binary32(result.values())
        .map(|values| values.iter().map(|value| value.to_bits()).collect())
}

fn bfloat16_bits(result: &DTypeConversionResult) -> Option<Vec<u16>> {
    kamerton_device_support::test_support::dtype_values_bfloat16(result.values())
        .map(|values| values.iter().map(|value| value.to_bits()).collect())
}
