//! Exact q8 codec tests through Burn's tensor program on both of its routes.

use std::error::Error;

use burn::tensor::{DType, Device, Int, Tensor, TensorData, Transaction};
use kamerton_dtypes::{BLOCKWISE_Q8_BLOCK_SIZE, BlockwiseQ8MomentKind};
use kamerton_host_optimizer::q8_test_cases::{Q8HardCase, load_hard_cases};

use super::{Q8SignKind, decode_blocks, encode_blocks};
use crate::backend_adapter::read_device_status;
use crate::graph_support::cpu_autodiff_device;

const BLOCK_SHAPE: [usize; 2] = [1, BLOCKWISE_Q8_BLOCK_SIZE];

#[rstest::rstest]
#[case::flex(cpu_autodiff_device().inner())]
#[cfg_attr(
    feature = "rocm",
    case::rocm(crate::graph_support::rocm_autodiff_device(0).inner())
)]
fn should_match_stored_codes_and_scale_when_burn_encodes_hard_cases(
    #[case] device: Device,
) -> Result<(), Box<dyn Error>> {
    // Given: the same inner device as the resident optimizer and the shared q8 logical blocks.
    let cases = load_hard_cases()?;
    for case in cases {
        if let Some(input) = &case.input {
            let values = Tensor::from_data(
                TensorData::new(input.clone(), BLOCK_SHAPE),
                (&device, DType::F32),
            );
            // When: Burn's device tensor program encodes the complete block.
            let encoded = encode_blocks(
                values,
                codebook(&device, &case)?,
                sign_kind(case.kind),
                BLOCKWISE_Q8_BLOCK_SIZE,
            );
            let output = Transaction::default()
                .register(encoded.codes)
                .register(encoded.scales)
                .register(encoded.status)
                .register(encoded.finite)
                .try_execute()?;
            // Then: the device completed a valid encode and matches the exact stored bytes.
            let [codes, scales, status, finite] = output.as_slice() else {
                return Err(format!("{}: incomplete Burn encode readback", case.id).into());
            };
            assert_valid(&case, status, finite)?;
            case.assert_encoded(codes.as_slice::<u8>()?, scales.as_slice::<f32>()?);
        }
    }
    Ok(())
}

#[rstest::rstest]
#[case::flex(cpu_autodiff_device().inner())]
#[cfg_attr(
    feature = "rocm",
    case::rocm(crate::graph_support::rocm_autodiff_device(0).inner())
)]
fn should_match_stored_words_when_burn_decodes_hard_cases(
    #[case] device: Device,
) -> Result<(), Box<dyn Error>> {
    // Given: the same inner device as the resident optimizer and the stored codes and scales.
    let cases = load_hard_cases()?;
    for case in cases {
        // When: Burn's device tensor program decodes the complete block.
        let decoded = decode_blocks(
            Tensor::zeros(BLOCK_SHAPE, (&device, DType::F32)),
            block_codes(&device, case.codes.clone()),
            block_scale(&device, case.scale),
            codebook(&device, &case)?,
            sign_kind(case.kind),
            BLOCKWISE_Q8_BLOCK_SIZE,
        );
        let output = Transaction::default()
            .register(decoded.values)
            .register(decoded.status)
            .register(decoded.finite)
            .try_execute()?;
        // Then: the device completed a valid decode and every binary32 word matches.
        let [values, status, finite] = output.as_slice() else {
            return Err(format!("{}: incomplete Burn decode readback", case.id).into());
        };
        assert_valid(&case, status, finite)?;
        case.assert_decoded(values.as_slice::<f32>()?);
    }
    Ok(())
}

const fn sign_kind(kind: BlockwiseQ8MomentKind) -> Q8SignKind {
    match kind {
        BlockwiseQ8MomentKind::First => Q8SignKind::Signed,
        BlockwiseQ8MomentKind::Second => Q8SignKind::Unsigned,
    }
}

fn block_codes(device: &Device, codes: Vec<u8>) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(codes, BLOCK_SHAPE), (device, DType::U8))
}

fn block_scale(device: &Device, scale: f32) -> Tensor<1> {
    Tensor::from_data(TensorData::new(vec![scale], [1]), (device, DType::F32))
}

fn codebook(device: &Device, case: &Q8HardCase) -> Result<Tensor<1>, Box<dyn Error>> {
    let values = super::super::authenticated_codebook(case.kind)?;
    Ok(Tensor::from_data(
        TensorData::new(values.to_vec(), [values.len()]),
        (device, DType::F32),
    ))
}

fn assert_valid(
    case: &Q8HardCase,
    status: &TensorData,
    finite: &TensorData,
) -> Result<(), Box<dyn Error>> {
    assert!(
        read_device_status(status)?,
        "{}: Burn rejected the block",
        case.id
    );
    assert!(
        read_device_status(finite)?,
        "{}: Burn reported non-finite data",
        case.id
    );
    Ok(())
}
