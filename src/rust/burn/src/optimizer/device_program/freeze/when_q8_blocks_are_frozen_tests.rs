//! Mixed q8 blocks re-encode logical frozen values; wholly frozen blocks preserve exact bytes.

use super::super::{Q8CurrentMoments, Q8ProgramInput, apply_q8_rank_two};
use super::when_cohorts_are_frozen_tests::scalars;
use crate::optimizer::{OptimizerFreezeSelection, authenticated_codebook, cohort_slice};
use burn::tensor::{DType, Device, Tensor, TensorData, Transaction};
use kamerton_configuration::{ModelConfiguration, ModelConfigurationValues, ParameterShapePlan};
use kamerton_dtypes::BlockwiseQ8MomentKind;
use std::error::Error;

const ELEMENTS: usize = 16 * 256;

fn model() -> Result<ModelConfiguration, Box<dyn Error>> {
    Ok(ModelConfiguration::new(ModelConfigurationValues {
        input_width: 16,
        model_width: 16,
        intermediate_width: 256,
        block_count: 1,
        output_width: 2,
        output_bias: false,
        rms_epsilon: 1.0e-6,
    })?)
}

fn original_codes(first: bool) -> Vec<u8> {
    (0..ELEMENTS)
        .map(|index| match index % 256 {
            0 if first => 0,
            255 => 255,
            _ if first => 127,
            _ => 0,
        })
        .collect()
}

fn run(mode: u8, explicit: bool) -> Result<Vec<TensorData>, Box<dyn Error>> {
    let model = model()?;
    let descriptor = ParameterShapePlan::new(&model).descriptor(4)?;
    let cohort = cohort_slice(&model, &descriptor)?;
    assert_eq!((cohort.start(), cohort.count()), (32, 256));
    let frozen = (32..288_u64)
        .filter(|ordinal| mode == 2 || (mode == 1 && (ordinal - 32) % 2 == 0))
        .collect::<Vec<_>>();
    let selection = OptimizerFreezeSelection::new(&model, &frozen, &"a".repeat(64))?;
    let mask = selection.active_mask()?;
    let device = Device::flex();
    let vector = |values: Vec<f32>| {
        Tensor::<1>::from_data(
            TensorData::new(values.clone(), [values.len()]),
            (&device, DType::F32),
        )
    };
    let codes = |first| {
        Tensor::from_data(
            TensorData::new(original_codes(first), [16, 256]),
            (&device, DType::U8),
        )
    };
    let scalars = scalars()?;
    let products = |beta| {
        vector(
            mask.iter()
                .map(|&active| if active == 1 { beta } else { 1.0 })
                .collect(),
        )
    };
    let result = apply_q8_rank_two(
        Q8ProgramInput {
            active_cohorts: explicit.then(|| vector(mask.iter().copied().map(f32::from).collect())),
            parameter: Tensor::ones([16, 256], (&device, DType::F32)),
            gradient: Tensor::full([16, 256], 4.0, (&device, DType::F32)),
            moments: Q8CurrentMoments {
                first_code: codes(true),
                first_scale: vector(vec![0.2; 16]),
                second_code: codes(false),
                second_scale: vector(vec![0.3; 16]),
                signed_codebook: vector(
                    authenticated_codebook(BlockwiseQ8MomentKind::First)?.to_vec(),
                ),
                unsigned_codebook: vector(
                    authenticated_codebook(BlockwiseQ8MomentKind::Second)?.to_vec(),
                ),
            },
            next_first_products: products(scalars.beta_one()),
            next_second_products: products(scalars.beta_two()),
        },
        cohort,
        scalars,
        true,
    );
    Ok(Transaction::default()
        .register(result.parameter)
        .register(result.first_code)
        .register(result.first_scale)
        .register(result.second_code)
        .register(result.second_scale)
        .register(result.status)
        .try_execute()?)
}

#[test]
fn should_preserve_every_q8_byte_when_the_complete_block_is_frozen() -> Result<(), Box<dyn Error>> {
    // Given: the selection freezes every down-column cohort.
    let mode = 2;
    // When: execute the actual rust_burn tensor program with that selection.
    let data = run(mode, true)?;
    // Then: parameters and codes/scales retain exact bits, with a valid numeric completion.
    assert_eq!(data[0].as_slice::<f32>()?, &[1.0; ELEMENTS]);
    assert_eq!(data[1].as_slice::<u8>()?, original_codes(true));
    assert_eq!(data[3].as_slice::<u8>()?, original_codes(false));
    assert_eq!(data[2].as_slice::<f32>()?, &[0.2; 16]);
    assert_eq!(data[4].as_slice::<f32>()?, &[0.3; 16]);
    assert!(crate::backend_adapter::read_device_status(&data[5])?);
    Ok(())
}

#[rstest::rstest]
#[case::first_moment(BlockwiseQ8MomentKind::First, 1, 2, 0.2)]
#[case::second_moment(BlockwiseQ8MomentKind::Second, 3, 4, 0.3)]
fn should_reencode_the_complete_mixed_block_without_updating_frozen_logical_moments(
    #[case] kind: BlockwiseQ8MomentKind,
    #[case] code_index: usize,
    #[case] scale_index: usize,
    #[case] old_scale: f32,
) -> Result<(), Box<dyn Error>> {
    // Given: alternating frozen down columns, including nonzero frozen first moments.
    let data = run(1, true)?;
    let scalars = scalars()?;
    let first = kind == BlockwiseQ8MomentKind::First;
    let beta = if first {
        scalars.beta_one()
    } else {
        scalars.beta_two()
    };
    let book = authenticated_codebook(kind)?;
    let logical = original_codes(first)
        .iter()
        .enumerate()
        .map(|(index, &code)| {
            let old = book[usize::from(code)] * old_scale;
            if index % 2 == 0 {
                old
            } else {
                old * beta + (if first { 4.0 } else { 16.0 }) * (1.0 - beta)
            }
        })
        .collect::<Vec<_>>();
    // When: the independent unchanged canonical codec consumes the complete logical block.
    let expected = crate::test_support::canonical_q8::encode(kind, &logical)?;
    // Then: the device program's codes and scales agree with that independent encoding.
    assert_eq!(data[code_index].as_slice::<u8>()?, expected.0);
    assert_eq!(data[scale_index].as_slice::<f32>()?, expected.1);
    assert_ne!(
        data[1].as_slice::<u8>()?[0],
        0,
        "mixed-block frozen representation must be allowed to move"
    );
    for index in (0..ELEMENTS).step_by(2) {
        assert_eq!(
            data[0].as_slice::<f32>()?[index].to_bits(),
            1.0_f32.to_bits()
        );
    }
    assert!(crate::backend_adapter::read_device_status(&data[5])?);
    Ok(())
}

#[test]
fn should_match_the_original_all_active_program_for_an_explicit_empty_selection()
-> Result<(), Box<dyn Error>> {
    // Given: mode zero leaves every cohort active, with either implicit or explicit selection.
    let mode = 0;
    // When: execute both forms through the same actual rust_burn tensor program.
    let original = run(mode, false)?;
    let selected = run(mode, true)?;
    // Then: every materialized payload and status agrees without rebaselining a vector.
    assert_eq!(original, selected);
    Ok(())
}
