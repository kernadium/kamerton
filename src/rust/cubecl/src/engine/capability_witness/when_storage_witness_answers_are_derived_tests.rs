//! The witness tables' known answers against independent host rounding oracles.

use half::bf16;

use super::{BFLOAT16_TABLE, BINARY32_TABLE};

#[rstest::rstest]
#[case::completed_match(Some(true))]
#[case::completed_mismatch(Some(false))]
#[case::execution_without_readback(None)]
fn should_require_completed_readback_when_a_storage_answer_is_projected(
    #[case] proof: Option<bool>,
) {
    // Given: the exact production witness table and an explicitly controlled execution outcome.
    let mut observed = BINARY32_TABLE.expected.to_vec();
    if proof == Some(false) {
        observed[0] ^= 1;
    }
    let witness = super::CubeClStorageWitness {
        data_type: kamerton_contracts::v1::ElementDataType::Binary32,
        left_bits: BINARY32_TABLE.left,
        right_bits: BINARY32_TABLE.right,
        expected_bits: BINARY32_TABLE.expected,
        observed_bits: proof.map(|_| observed),
    };
    // When: the same projection used by capabilities and ordinary admission observes the witness.
    let answer = witness.answer();
    // Then: no readback is unknown, and a completed mismatch alone is an evidenced negative.
    assert_eq!(
        answer,
        proof.map_or(
            kamerton_contracts::v1::CapabilityAnswer::NotClaimed,
            kamerton_contracts::v1::CapabilityAnswer::Proven
        )
    );
}

#[test]
fn should_match_an_independent_bfloat16_oracle_when_bfloat16_answers_are_derived() {
    // Given: the bf16 witness operands and the `half` crate's round-to-nearest-even conversion.
    let table = &BFLOAT16_TABLE;

    // When: each operand is stored once, the stored values are added in binary32, and the sum is
    // stored once.
    let derived = table
        .left
        .map(f32::from_bits)
        .map(|left| bf16::from_f32(left).to_f32());
    let right = table
        .right
        .map(f32::from_bits)
        .map(|value| bf16::from_f32(value).to_f32());
    let mut expected = [0_u32; 6];
    for (index, slot) in expected.iter_mut().enumerate() {
        *slot = bf16::from_f32(derived[index] + right[index])
            .to_f32()
            .to_bits();
    }

    // Then: the table's known answers are exactly the oracle's single-store results.
    assert_eq!(table.expected, expected);
}

#[test]
fn should_match_host_binary32_addition_when_binary32_answers_are_derived() {
    // Given: the binary32 witness operands.
    let table = &BINARY32_TABLE;

    // When: the host adds each pair in IEEE binary32 with round-to-nearest-even.
    let mut expected = [0_u32; 6];
    for (index, slot) in expected.iter_mut().enumerate() {
        *slot = (f32::from_bits(table.left[index]) + f32::from_bits(table.right[index])).to_bits();
    }

    // Then: the table's known answers are exactly the host's rounded sums.
    assert_eq!(table.expected, expected);
}
