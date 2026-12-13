//! Resident Burn tensor expressions for one nonalias optimizer reset candidate.

use burn::tensor::{Bool, Int, IntDType, Tensor};

use super::q8::{Q8_BLOCK_SIZE, Q8SignKind, pad_to_blocks_u8, unpad_flat_u8};
use super::{
    Binary32Transition, Q8CurrentMoments, Q8Transition, encode_blocks, finite, valid_product,
};

pub(crate) struct ResetAgeInput {
    pub(crate) current_first: Tensor<1>,
    pub(crate) current_second: Tensor<1>,
    pub(crate) current_count: Tensor<1, Int>,
    pub(crate) selected_cohorts: Tensor<1, Int>,
}

pub(crate) struct ResetAgeTransition {
    pub(crate) first_beta_product: Tensor<1>,
    pub(crate) second_beta_product: Tensor<1>,
    pub(crate) update_count: Tensor<1, Int>,
    pub(crate) status: Tensor<1, Bool>,
    pub(crate) finite: Tensor<1, Bool>,
}

pub(crate) struct ResetBinary32Input<const DIMENSION: usize> {
    pub(crate) parameter: Tensor<DIMENSION>,
    pub(crate) current_first: Tensor<DIMENSION>,
    pub(crate) current_second: Tensor<DIMENSION>,
    pub(crate) replacement_mask: Tensor<DIMENSION, Int>,
    pub(crate) replacement_values: Tensor<DIMENSION>,
}

pub(crate) struct ResetQ8Input {
    pub(crate) parameter: Tensor<2>,
    pub(crate) moments: Q8CurrentMoments,
    pub(crate) replacement_mask: Tensor<2, Int>,
    pub(crate) replacement_values: Tensor<2>,
}

pub(crate) fn reset_ages(input: ResetAgeInput, expected_count: u64) -> ResetAgeTransition {
    let selected = input.selected_cohorts.clone().equal_elem(1_u8);
    let first = input.current_first.clone().mask_fill(selected.clone(), 1.0);
    let second = input.current_second.clone().mask_fill(selected, 1.0);
    let finite = finite(input.current_first.clone())
        .bool_and(finite(input.current_second.clone()))
        .bool_and(finite(first.clone()))
        .bool_and(finite(second.clone()));
    let status = valid_product(input.current_first)
        .bool_and(valid_product(input.current_second))
        .bool_and(input.selected_cohorts.lower_equal_elem(1_u8).all())
        .bool_and(input.current_count.clone().equal_elem(expected_count))
        .bool_and(valid_product(first.clone()))
        .bool_and(valid_product(second.clone()));
    ResetAgeTransition {
        first_beta_product: first,
        second_beta_product: second,
        update_count: input.current_count,
        status,
        finite,
    }
}

pub(crate) fn reset_binary32<const DIMENSION: usize>(
    input: ResetBinary32Input<DIMENSION>,
) -> Binary32Transition<DIMENSION> {
    let selected = input.replacement_mask.clone().equal_elem(1_u8);
    let parameter = input
        .parameter
        .clone()
        .mask_where(selected.clone(), input.replacement_values.clone());
    let first = input.current_first.clone().mask_fill(selected.clone(), 0.0);
    let second = input.current_second.clone().mask_fill(selected, 0.0);
    let finite = finite(input.parameter)
        .bool_and(finite(input.current_first))
        .bool_and(finite(input.current_second.clone()))
        .bool_and(finite(input.replacement_values))
        .bool_and(finite(parameter.clone()))
        .bool_and(finite(first.clone()))
        .bool_and(finite(second.clone()));
    let status = finite
        .clone()
        .bool_and(input.current_second.greater_equal_elem(0.0).all())
        .bool_and(input.replacement_mask.lower_equal_elem(1_u8).all())
        .bool_and(second.clone().greater_equal_elem(0.0).all());
    Binary32Transition {
        parameter,
        first_moment: first,
        second_moment: second,
        status,
        finite,
    }
}

pub(crate) fn reset_q8(input: ResetQ8Input) -> Q8Transition {
    let [rows, columns] = input.parameter.dims();
    let element_count = rows * columns;
    let decoded = input.moments.decode(&input.parameter);
    let selected = input.replacement_mask.clone().equal_elem(1_u8);
    let parameter = input
        .parameter
        .clone()
        .mask_where(selected.clone(), input.replacement_values.clone());
    let next_first = decoded.first.mask_fill(selected.clone(), 0.0);
    let next_second = decoded.second.mask_fill(selected, 0.0);
    let first = encode_blocks(
        next_first,
        input.moments.signed_codebook,
        Q8SignKind::Signed,
        element_count,
    );
    let second = encode_blocks(
        next_second,
        input.moments.unsigned_codebook,
        Q8SignKind::Unsigned,
        element_count,
    );
    let (first_code, first_scale) = retain_unchanged_blocks(
        input.moments.first_code,
        input.moments.first_scale,
        first.codes,
        first.scales,
        input.replacement_mask.clone(),
        element_count,
    );
    let (second_code, second_scale) = retain_unchanged_blocks(
        input.moments.second_code,
        input.moments.second_scale,
        second.codes,
        second.scales,
        input.replacement_mask.clone(),
        element_count,
    );
    let finite = finite(input.parameter)
        .bool_and(finite(input.replacement_values))
        .bool_and(finite(parameter.clone()))
        .bool_and(decoded.finite)
        .bool_and(first.finite)
        .bool_and(second.finite);
    let status = finite
        .clone()
        .bool_and(input.replacement_mask.lower_equal_elem(1_u8).all())
        .bool_and(decoded.valid)
        .bool_and(first.status)
        .bool_and(second.status);
    Q8Transition {
        parameter,
        first_code,
        first_scale,
        second_code,
        second_scale,
        status,
        finite,
    }
}

pub(super) fn retain_unchanged_blocks(
    current_codes: Tensor<2, Int>,
    current_scales: Tensor<1>,
    encoded_codes: Tensor<2, Int>,
    encoded_scales: Tensor<1>,
    replacement_mask: Tensor<2, Int>,
    element_count: usize,
) -> (Tensor<2, Int>, Tensor<1>) {
    let shape = current_codes.dims();
    let (mask_matrix, blocks) = pad_to_blocks_u8(
        replacement_mask.reshape([element_count]).cast(IntDType::U8),
        element_count,
        0_u8,
    );
    let padded_length = blocks * Q8_BLOCK_SIZE;
    let changed = mask_matrix.equal_elem(1_u8).any_dim(1).reshape([blocks]);
    let (current_matrix, _) =
        pad_to_blocks_u8(current_codes.reshape([element_count]), element_count, 0_u8);
    let (encoded_matrix, _) =
        pad_to_blocks_u8(encoded_codes.reshape([element_count]), element_count, 0_u8);
    let changed_matrix = changed
        .clone()
        .reshape([blocks, 1])
        .expand([blocks, Q8_BLOCK_SIZE]);
    let kept_padded = current_matrix
        .mask_where(changed_matrix, encoded_matrix)
        .reshape([padded_length]);
    let codes = unpad_flat_u8(kept_padded, element_count, padded_length);
    let scales = current_scales.mask_where(changed, encoded_scales);
    (codes.reshape(shape), scales)
}
