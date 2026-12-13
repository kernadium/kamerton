//! Existing tensor-local Q8 decode, AdamW transition and encode ownership.

use burn::tensor::{Bool, Int, Tensor};

mod codec;
pub(super) use codec::{
    Q8_BLOCK_SIZE, Q8SignKind, decode_blocks, encode_blocks, pad_to_blocks_u8, unpad_flat_u8,
};

use super::{AdamProgramInput, Q8ProgramInput, Q8Transition, apply_adamw, freeze, product_matrix};
use crate::optimizer::{OptimizerCohortSlice, OptimizerStepScalars};

pub(super) struct Q8MomentInput {
    pub(super) codes: Tensor<2, Int>,
    pub(super) scales: Tensor<1>,
    pub(super) codebook: Tensor<1>,
}

impl Q8MomentInput {
    pub(super) fn from_borrowed_blocks(
        codes: &Tensor<2, Int>,
        scales: &Tensor<1>,
        codebook: &Tensor<1>,
    ) -> Self {
        Self {
            codes: codes.clone(),
            scales: scales.clone(),
            codebook: codebook.clone(),
        }
    }
}

pub(super) struct DecodedQ8Blocks {
    pub(super) values: Tensor<2>,
    pub(super) status: Tensor<1, Bool>,
    pub(super) finite: Tensor<1, Bool>,
}

pub(super) struct EncodedQ8Blocks {
    pub(super) codes: Tensor<2, Int>,
    pub(super) scales: Tensor<1>,
    pub(super) status: Tensor<1, Bool>,
    pub(super) finite: Tensor<1, Bool>,
}

pub(crate) fn apply_q8_rank_two(
    input: Q8ProgramInput,
    cohort: OptimizerCohortSlice,
    scalars: OptimizerStepScalars,
    decayable: bool,
) -> Q8Transition {
    let active = input.active_cohorts.map(|mask| {
        input
            .parameter
            .ones_like()
            .mul(product_matrix(mask, cohort))
    });
    let [rows, columns] = input.parameter.dims();
    let element_count = rows * columns;
    let decoded = input.moments.decode(&input.parameter);
    let transition = apply_adamw(
        AdamProgramInput {
            active: active.clone(),
            parameter: input.parameter,
            gradient: input.gradient,
            current_first: decoded.first,
            current_second: decoded.second,
            next_first_products: product_matrix(input.next_first_products, cohort),
            next_second_products: product_matrix(input.next_second_products, cohort),
        },
        scalars,
        decayable,
    );
    let first = encode_blocks(
        transition.first_moment,
        input.moments.signed_codebook,
        Q8SignKind::Signed,
        element_count,
    );
    let second = encode_blocks(
        transition.second_moment,
        input.moments.unsigned_codebook,
        Q8SignKind::Unsigned,
        element_count,
    );
    let transition = Q8Transition {
        parameter: transition.parameter,
        first_code: first.codes,
        first_scale: first.scales,
        second_code: second.codes,
        second_scale: second.scales,
        status: transition
            .status
            .bool_and(decoded.valid)
            .bool_and(first.status)
            .bool_and(second.status),
        finite: transition
            .finite
            .bool_and(decoded.finite)
            .bool_and(first.finite)
            .bool_and(second.finite),
    };
    freeze::retain_q8_blocks(
        transition,
        (input.moments.first_code, input.moments.first_scale),
        (input.moments.second_code, input.moments.second_scale),
        active,
    )
}

pub(super) struct DecodedMoments {
    pub(super) first: Tensor<2>,
    pub(super) second: Tensor<2>,
    pub(super) valid: Tensor<1, Bool>,
    pub(super) finite: Tensor<1, Bool>,
}

pub(super) fn decode_moments(
    parameter: &Tensor<2>,
    first: Q8MomentInput,
    second: Q8MomentInput,
) -> DecodedMoments {
    let element_count = parameter.dims().into_iter().product();
    let first = decode_blocks(
        parameter.zeros_like(),
        first.codes,
        first.scales,
        first.codebook,
        Q8SignKind::Signed,
        element_count,
    );
    let second = decode_blocks(
        parameter.zeros_like(),
        second.codes,
        second.scales,
        second.codebook,
        Q8SignKind::Unsigned,
        element_count,
    );
    DecodedMoments {
        first: first.values,
        second: second.values,
        valid: first.status.bool_and(second.status),
        finite: first.finite.bool_and(second.finite),
    }
}
