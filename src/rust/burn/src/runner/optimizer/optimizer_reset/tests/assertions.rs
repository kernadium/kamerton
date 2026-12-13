//! Independent host assertions for the complete reset candidate bytes.

use std::error::Error;

use kamerton_configuration::ParameterShapePlan;
use kamerton_dtypes::{
    BlockwiseQ8MomentKind, decode_blockwise_q8_codebook_payload,
    reconstruct_blockwise_q8_codebook_payload,
};
use kamerton_tensorpack::TensorRecord;

use crate::optimizer::OptimizerResetEventSlice;

use super::support::{binary32_words, material_value, record};

pub(super) fn assert_parameter_transition(
    plan: &ParameterShapePlan,
    before: &[TensorRecord],
    after: &[TensorRecord],
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let old = binary32_words(record(before, descriptor.canonical_name())?);
        let new = binary32_words(record(after, descriptor.canonical_name())?);
        for (element, (old, new)) in old.iter().zip(&new).enumerate() {
            let replacement =
                expected_replacement(&descriptor, u64::try_from(element)?, selections)?;
            assert_eq!(
                *new,
                replacement.map_or(*old, f32::to_bits),
                "{}[{element}]",
                descriptor.canonical_name()
            );
        }
    }
    Ok(())
}

pub(super) fn assert_optimizer_transition(
    plan: &ParameterShapePlan,
    before: &[TensorRecord],
    after: &[TensorRecord],
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        for (suffix, kind) in [
            ("first_moment", BlockwiseQ8MomentKind::First),
            ("second_moment", BlockwiseQ8MomentKind::Second),
        ] {
            let base = format!("{}.{suffix}", descriptor.canonical_name());
            if record(before, &base).is_ok() {
                assert_binary_moment(&descriptor, &base, before, after, selections)?;
            } else {
                assert_q8_moment(&descriptor, &base, kind, before, after, selections)?;
            }
        }
    }
    assert_age_transition(before, after, selections)
}

fn assert_binary_moment(
    descriptor: &kamerton_configuration::ParameterShapeDescriptor,
    name: &str,
    before: &[TensorRecord],
    after: &[TensorRecord],
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    let old = binary32_words(record(before, name)?);
    let new = binary32_words(record(after, name)?);
    for (element, (old, new)) in old.iter().zip(&new).enumerate() {
        let selected =
            expected_replacement(descriptor, u64::try_from(element)?, selections)?.is_some();
        assert_eq!(*new, if selected { 0 } else { *old }, "{name}[{element}]");
    }
    Ok(())
}

fn assert_q8_moment(
    descriptor: &kamerton_configuration::ParameterShapeDescriptor,
    name: &str,
    kind: BlockwiseQ8MomentKind,
    before: &[TensorRecord],
    after: &[TensorRecord],
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    let code_name = format!("{name}.moment_code");
    let scale_name = format!("{name}.moment_scale");
    let old_codes = record(before, &code_name)?.payload();
    let new_codes = record(after, &code_name)?.payload();
    let old_scales = binary32_words(record(before, &scale_name)?);
    let new_scales = binary32_words(record(after, &scale_name)?);
    let codebook =
        decode_blockwise_q8_codebook_payload(&reconstruct_blockwise_q8_codebook_payload(kind));
    let mut values = Vec::with_capacity(old_codes.len());
    let mut changed_blocks = Vec::with_capacity(old_scales.len());
    for (block, old_scale) in old_scales.iter().copied().enumerate() {
        let start = block * 256;
        let end = (start + 256).min(old_codes.len());
        let scale = f32::from_bits(old_scale);
        let mut changed = false;
        for (offset, code) in old_codes[start..end].iter().enumerate() {
            let selected =
                expected_replacement(descriptor, u64::try_from(start + offset)?, selections)?
                    .is_some();
            values.push(if selected {
                0.0
            } else {
                scale * codebook[usize::from(*code)]
            });
            changed |= selected;
        }
        changed_blocks.push(changed);
    }
    let (encoded, scales) = crate::test_support::canonical_q8::encode(kind, &values)?;
    for (block, changed) in changed_blocks.into_iter().enumerate() {
        let start = block * 256;
        let end = (start + 256).min(old_codes.len());
        let expected_codes = if changed {
            &encoded[start..end]
        } else {
            &old_codes[start..end]
        };
        let expected_scale = if changed {
            scales[block].to_bits()
        } else {
            old_scales[block]
        };
        assert_eq!(&new_codes[start..end], expected_codes);
        assert_eq!(new_scales[block], expected_scale, "{scale_name}[{block}]");
    }
    Ok(())
}

fn assert_age_transition(
    before: &[TensorRecord],
    after: &[TensorRecord],
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    for name in [
        "optimizer_state.first_beta_product",
        "optimizer_state.second_beta_product",
    ] {
        let old = binary32_words(record(before, name)?);
        let new = binary32_words(record(after, name)?);
        for (ordinal, (old, new)) in old.iter().zip(&new).enumerate() {
            let selected = selections.iter().any(|slice| {
                usize::try_from(slice.selection().update_cohort_ordinal()) == Ok(ordinal)
            });
            assert_eq!(*new, if selected { 1.0_f32.to_bits() } else { *old });
        }
    }
    assert_eq!(
        record(after, "optimizer_state.update_count")?.payload(),
        record(before, "optimizer_state.update_count")?.payload()
    );
    Ok(())
}

fn expected_replacement(
    descriptor: &kamerton_configuration::ParameterShapeDescriptor,
    element: u64,
    slices: &[OptimizerResetEventSlice],
) -> Result<Option<f32>, Box<dyn Error>> {
    kamerton_host_optimizer::reset::resident_test_support::expected_reset_element_value(
        descriptor,
        element,
        slices,
        material_value,
    )
}
