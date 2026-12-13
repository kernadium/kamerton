//! Signed-zero and lower-code tie discriminators for the fixed q8 tensor program.

use burn::tensor::{DType, Int, Tensor, TensorData, Transaction};

use super::{Q8SignKind, decode_blocks, encode_blocks};
use crate::backend_adapter::read_device_status;

#[test]
fn should_encode_q8_zero_and_tie_vectors_on_host_tensor_backend()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a test-only host storage double, not a physical ROCm route.
    let device = crate::graph_support::cpu_autodiff_device();
    // When: execute the actual q8 tensor program over retained zero and tie vectors.
    let observed = assert_signed_zero_encoding_on(&device);
    // Then: the helper's exact OPT-STATE-001 code/scale assertions must all succeed.
    observed
}

pub(crate) fn assert_signed_zero_encoding_on(
    device: &burn::tensor::Device,
) -> Result<(), Box<dyn std::error::Error>> {
    let codebook =
        super::super::authenticated_codebook(kamerton_dtypes::BlockwiseQ8MomentKind::First)?;
    let half_smallest_magnitude = codebook[128] * 0.5;
    let values = Tensor::from_data(
        TensorData::new(
            vec![
                1.0_f32,
                1.0e-9,
                -1.0e-9,
                2.0_f32.powi(-30),
                half_smallest_magnitude,
                f32::from_bits(1),
                0.0,
                -0.0,
                1.0e-4,
            ],
            [1, 9],
        ),
        (device, DType::F32),
    );
    let codebook = Tensor::from_data(
        TensorData::new(codebook.to_vec(), [256]),
        (device, DType::F32),
    );
    let encoded = encode_blocks(values, codebook, Q8SignKind::Signed, 9);
    let mut boundary = Transaction::default()
        .register(encoded.codes)
        .register(encoded.scales)
        .register(encoded.status)
        .try_execute()?
        .into_iter();
    assert_eq!(
        boundary.next().ok_or("missing codes")?.as_slice::<u8>()?,
        &[u8::MAX, 127, 127, 127, 127, 127, 127, 127, 134]
    );
    assert_eq!(
        boundary.next().ok_or("missing scale")?.as_slice::<f32>()?,
        &[1.0]
    );
    assert!(read_device_status(
        &boundary.next().ok_or("missing status")?
    )?);
    assert!(boundary.next().is_none());
    assert_zero_scale_encoding_and_decode_refusal(device)?;
    Ok(())
}

fn assert_zero_scale_encoding_and_decode_refusal(
    device: &burn::tensor::Device,
) -> Result<(), Box<dyn std::error::Error>> {
    // OPT-STATE-001 retained codec vectors: both input zero signs encode as 127 at positive-zero scale.
    let codebook =
        super::super::authenticated_codebook(kamerton_dtypes::BlockwiseQ8MomentKind::First)?;
    let codebook = Tensor::from_data(
        TensorData::new(codebook.to_vec(), [256]),
        (device, DType::F32),
    );
    let values = Tensor::from_data(
        TensorData::new(vec![0.0_f32, -0.0], [1, 2]),
        (device, DType::F32),
    );
    let encoded = encode_blocks(values, codebook.clone(), Q8SignKind::Signed, 2);
    let destination = Tensor::<2>::zeros([1, 2], (device, DType::F32));
    let decoded = decode_blocks(
        destination.clone(),
        encoded.codes.clone(),
        encoded.scales.clone(),
        codebook.clone(),
        Q8SignKind::Signed,
        2,
    );
    let invalid_codes = Tensor::<2, Int>::from_data(
        TensorData::new(vec![127_u8, 128], [1, 2]),
        (device, DType::U8),
    );
    let invalid = decode_blocks(
        destination,
        invalid_codes,
        encoded.scales.clone(),
        codebook,
        Q8SignKind::Signed,
        2,
    );
    let mut boundary = Transaction::default()
        .register(encoded.codes)
        .register(encoded.scales)
        .register(decoded.values)
        .register(encoded.status)
        .register(decoded.status)
        .register(invalid.status)
        .try_execute()?
        .into_iter();
    assert_zero_scale_boundary(&mut boundary)
}

fn assert_zero_scale_boundary(
    boundary: &mut impl Iterator<Item = TensorData>,
) -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(
        boundary
            .next()
            .ok_or("missing zero codes")?
            .as_slice::<u8>()?,
        &[127, 127]
    );
    let scales = boundary.next().ok_or("missing zero scale")?;
    assert_eq!(
        scales
            .as_slice::<f32>()?
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [0]
    );
    let decoded = boundary.next().ok_or("missing decoded zeros")?;
    assert_eq!(
        decoded
            .as_slice::<f32>()?
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [0, 0]
    );
    assert!(read_device_status(
        &boundary.next().ok_or("missing encode status")?
    )?);
    assert!(read_device_status(
        &boundary.next().ok_or("missing decode status")?
    )?);
    assert!(!read_device_status(
        &boundary.next().ok_or("missing invalid status")?
    )?);
    assert!(boundary.next().is_none());
    Ok(())
}

fn clamp_moment_sign(value: f32, sign_kind: Q8SignKind) -> f32 {
    match sign_kind {
        Q8SignKind::Signed => value,
        Q8SignKind::Unsigned => value.max(0.0),
    }
}

fn build_multiblock_q8_fixture(book: &[f32; 256], sign_kind: Q8SignKind) -> Vec<f32> {
    let mut values = Vec::with_capacity(3 * 256 + 17);
    // Block 0: all-zero block with alternating +0.0 / -0.0.
    values.extend((0..256).map(|offset| if offset % 2 == 0 { 0.0 } else { -0.0 }));
    // Block 1: exact codebook midpoints (ties) and endpoints.
    values.push(1.0);
    values.extend((1..255).map(|offset| 0.5 * (book[offset] + book[offset + 1])));
    values.push(match sign_kind {
        Q8SignKind::Signed => -1.0,
        Q8SignKind::Unsigned => 0.0,
    });
    // Block 2: scaled non-unit amplitudes across the full dynamic range.
    values.extend((0..256).map(|offset| clamp_moment_sign(book[offset] * 3.75, sign_kind)));
    // Tail block: partial 17-element block with exact zero, scale peak, and midpoints.
    values.push(0.0);
    values.push(2.5);
    values.extend((2..17).map(|offset| {
        let midpoint = 0.5 * (book[offset * 10] + book[offset * 10 + 1]);
        clamp_moment_sign(midpoint, sign_kind) * 2.5
    }));
    values
}

fn assert_multiblock_q8_boundary(
    boundary: &mut impl Iterator<Item = TensorData>,
    expected_codes: &[u8],
    expected_scales: &[f32],
    expected_decoded: &[u32],
) -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(
        boundary.next().ok_or("missing codes")?.as_slice::<u8>()?,
        expected_codes
    );
    let observed_scales: Vec<u32> = boundary
        .next()
        .ok_or("missing scales")?
        .as_slice::<f32>()?
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let expected_scale_bits: Vec<u32> = expected_scales
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(observed_scales, expected_scale_bits);
    assert!(read_device_status(
        &boundary.next().ok_or("missing encode status")?
    )?);
    assert!(read_device_status(
        &boundary.next().ok_or("missing encode finite")?
    )?);
    let observed_decoded: Vec<u32> = boundary
        .next()
        .ok_or("missing decoded")?
        .as_slice::<f32>()?
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(observed_decoded, expected_decoded);
    assert!(read_device_status(
        &boundary.next().ok_or("missing decode status")?
    )?);
    assert!(read_device_status(
        &boundary.next().ok_or("missing decode finite")?
    )?);
    assert!(boundary.next().is_none());
    Ok(())
}

#[rstest::rstest]
#[case::signed_multiblock_tail(kamerton_dtypes::BlockwiseQ8MomentKind::First, 1)]
#[case::unsigned_multiblock_tail(kamerton_dtypes::BlockwiseQ8MomentKind::Second, 1)]
#[case::signed_chunked_tail(kamerton_dtypes::BlockwiseQ8MomentKind::First, 22)]
#[case::unsigned_chunked_tail(kamerton_dtypes::BlockwiseQ8MomentKind::Second, 22)]
fn should_match_canonical_q8_codec_when_encoding_full_blocks_and_partial_tail(
    #[case] kind: kamerton_dtypes::BlockwiseQ8MomentKind,
    #[case] repeat_count: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: full 256-element blocks plus a partial tail spanning single- and multi-chunk ranges.
    let device = crate::graph_support::cpu_autodiff_device();
    let sign_kind = match kind {
        kamerton_dtypes::BlockwiseQ8MomentKind::First => Q8SignKind::Signed,
        kamerton_dtypes::BlockwiseQ8MomentKind::Second => Q8SignKind::Unsigned,
    };
    let book = super::super::authenticated_codebook(kind)?;
    let fixture = build_multiblock_q8_fixture(&book, sign_kind);
    let mut host_values = Vec::with_capacity(fixture.len() * repeat_count);
    for _ in 0..repeat_count {
        host_values.extend_from_slice(&fixture);
    }
    let element_count = host_values.len();
    let (expected_codes, expected_scales) =
        crate::test_support::canonical_q8::encode(kind, &host_values)?;
    let expected_decoded: Vec<u32> = expected_codes
        .iter()
        .enumerate()
        .map(|(index, &code)| (book[usize::from(code)] * expected_scales[index / 256]).to_bits())
        .collect();
    let values = Tensor::from_data(
        TensorData::new(host_values, [1, element_count]),
        (&device, DType::F32),
    );
    let codebook = Tensor::from_data(TensorData::new(book.to_vec(), [256]), (&device, DType::F32));
    // When: vectorized encode_blocks and decode_blocks process all full blocks and the partial tail.
    let encoded = encode_blocks(values, codebook.clone(), sign_kind, element_count);
    let decoded = decode_blocks(
        Tensor::<2>::zeros([1, element_count], (&device, DType::F32)),
        encoded.codes.clone(),
        encoded.scales.clone(),
        codebook,
        sign_kind,
        element_count,
    );
    let mut boundary = Transaction::default()
        .register(encoded.codes)
        .register(encoded.scales)
        .register(encoded.status)
        .register(encoded.finite)
        .register(decoded.values)
        .register(decoded.status)
        .register(decoded.finite)
        .try_execute()?
        .into_iter();
    // Then: every code byte, scale bit, decoded bit, and status agrees bit-for-bit with canonical Q8.
    assert_multiblock_q8_boundary(
        &mut boundary,
        &expected_codes,
        &expected_scales,
        &expected_decoded,
    )
}
