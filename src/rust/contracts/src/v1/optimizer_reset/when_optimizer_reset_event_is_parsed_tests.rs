//! Exact reset-event grammar parsing round-trip and refusal contract tests.

use std::error::Error;

use rstest::rstest;

use super::{
    OptimizerResetCoordinate, OptimizerResetEventSlice, OptimizerResetEventValues,
    OptimizerResetRepresentationError, OptimizerResetSelection,
    encode_optimizer_reset_event_values, parse_optimizer_reset_event,
};

fn hex_digest(digit: char) -> String {
    std::iter::repeat_n(digit, 64).collect()
}

fn slice_fixture(
    block_number: u64,
    intermediate_index: u64,
    neuron_reset_generation: u32,
    update_cohort_ordinal: u64,
) -> OptimizerResetEventSlice {
    let selection = OptimizerResetSelection::new(
        OptimizerResetCoordinate::new(block_number, intermediate_index),
        update_cohort_ordinal,
        neuron_reset_generation,
    );
    OptimizerResetEventSlice::new(selection, hex_digest('a'), hex_digest('b'), hex_digest('c'))
}

fn encode_sample(
    policy_identity: Option<&str>,
    slices: &[OptimizerResetEventSlice],
) -> Result<Vec<u8>, Box<dyn Error>> {
    let action_identity = hex_digest('1');
    let initialization_identity = hex_digest('2');
    let pre_generation_id = hex_digest('3');
    let post_generation_id = hex_digest('4');
    let pre_ledger_sha256 = hex_digest('5');
    let post_ledger_sha256 = hex_digest('6');
    let values = OptimizerResetEventValues {
        action_identity_sha256: &action_identity,
        initialization_event_identity_sha256: &initialization_identity,
        policy_identity_sha256: policy_identity,
        parameter_seed: "0x0123456789abcdef",
        optimizer_variant_identifier: "hybrid_blockwise_adamw8bit",
        pre_parameter_generation_id: &pre_generation_id,
        post_parameter_generation_id: &post_generation_id,
        pre_generation_ledger_sha256: &pre_ledger_sha256,
        post_generation_ledger_sha256: &post_ledger_sha256,
    };
    Ok(encode_optimizer_reset_event_values(&values, slices, true)?)
}

enum ResetEventMutation {
    InvalidUtf8,
    TruncatedPayload,
    TrailingSpace,
    EscapedQuote,
    NonDecimalBlockNumber,
    OverflowGeneration,
}

impl ResetEventMutation {
    fn build(self) -> Result<Vec<u8>, Box<dyn Error>> {
        let encoded = encode_sample(None, &[slice_fixture(0, 1, 1, 2)])?;
        let text = std::str::from_utf8(&encoded)?;
        let mutated = match self {
            Self::InvalidUtf8 => vec![0xff, 0xfe],
            Self::TruncatedPayload => encoded[..encoded.len() - 4].to_vec(),
            Self::TrailingSpace => {
                let mut bytes = encoded;
                bytes.push(b' ');
                bytes
            }
            Self::EscapedQuote => text
                .replacen("0x0123456789abcdef", "0x0123\\456789abcdef", 1)
                .into_bytes(),
            Self::NonDecimalBlockNumber => text
                .replacen("\"block_number\":\"0\"", "\"block_number\":\"x\"", 1)
                .into_bytes(),
            Self::OverflowGeneration => text
                .replacen(
                    "\"neuron_reset_generation\":1",
                    "\"neuron_reset_generation\":4294967296",
                    1,
                )
                .into_bytes(),
        };
        Ok(mutated)
    }
}

#[rstest]
#[case::without_policy(None)]
#[case::with_policy(Some("7777777777777777777777777777777777777777777777777777777777777777"))]
fn should_round_trip_encoded_reset_events_when_policy_and_multiple_slices_are_valid(
    #[case] policy_identity: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    // Given: one canonically encoded reset event covering two ordered slices.
    let expected_slices = vec![slice_fixture(0, 1, 1, 2), slice_fixture(1, 3, 2, 5)];
    let encoded = encode_sample(policy_identity, &expected_slices)?;

    // When: the strict event parser decodes those exact wire bytes.
    let wire_text = std::str::from_utf8(&encoded)?;
    let parsed = parse_optimizer_reset_event(&encoded)?;

    // Then: wire JSON matches literal schema and slice syntax and parsed fields match every input.
    let expected_policy_member = match policy_identity {
        Some(value) => format!("\"policy_identity_sha256\":\"{value}\""),
        None => "\"policy_identity_sha256\":null".to_owned(),
    };
    let expected_first_slice = format!(
        "{{\"block_number\":\"0\",\"intermediate_index\":\"1\",\"neuron_reset_generation\":1,\"reset_slice_sha256\":{{\"down_projection_column\":\"{}\",\"gate_projection_row\":\"{}\",\"up_projection_row\":\"{}\"}},\"update_cohort_ordinal\":\"2\"}}",
        hex_digest('c'),
        hex_digest('b'),
        hex_digest('a'),
    );
    assert!(wire_text.contains("\"schema\":\"kamerton.neuron-reset-event/v1\""));
    assert!(wire_text.contains(&expected_policy_member));
    assert!(wire_text.contains(&expected_first_slice));
    assert_eq!(parsed.schema, "kamerton.neuron-reset-event/v1");
    assert_eq!(parsed.values.policy_identity_sha256, policy_identity);
    assert_eq!(parsed.values.parameter_seed, "0x0123456789abcdef");
    assert_eq!(
        parsed.values.optimizer_variant_identifier,
        "hybrid_blockwise_adamw8bit"
    );
    assert_eq!(parsed.selected_slices, expected_slices);
    Ok(())
}

#[rstest]
#[case::invalid_utf8(ResetEventMutation::InvalidUtf8, "reset event encoding")]
#[case::truncated_payload(ResetEventMutation::TruncatedPayload, "reset event grammar")]
#[case::trailing_space(ResetEventMutation::TrailingSpace, "reset event grammar")]
#[case::escaped_quote(ResetEventMutation::EscapedQuote, "reset event grammar")]
#[case::non_decimal_block_number(ResetEventMutation::NonDecimalBlockNumber, "reset event decimal")]
#[case::u32_generation_overflow(ResetEventMutation::OverflowGeneration, "reset event generation")]
fn should_refuse_malformed_wire_or_numeric_fields_when_parsing_reset_events(
    #[case] mutation: ResetEventMutation,
    #[case] expected_reason: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a canonical reset event mutated with one isolated wire or numeric defect.
    let payload = mutation.build()?;

    // When: the strict forward parser decodes the mutated bytes.
    let observed = parse_optimizer_reset_event(&payload);

    // Then: the parser refuses with the exact bounded reason for that defect.
    assert_eq!(observed.err(), Some(expected_reason));
    Ok(())
}

#[rstest]
#[case::invalid_authority(
    OptimizerResetRepresentationError::InvalidAuthority("configuration_sha256"),
    "invalid reset authority: configuration_sha256"
)]
#[case::invalid_material(
    OptimizerResetRepresentationError::InvalidMaterial("slice_digest"),
    "invalid reset material: slice_digest"
)]
#[case::extent_unrepresentable(
    OptimizerResetRepresentationError::ExtentUnrepresentable,
    "reset extent is not representable on this target"
)]
#[case::allocation_failed(
    OptimizerResetRepresentationError::AllocationFailed,
    "reset representation allocation failed"
)]
fn should_preserve_stable_message_when_reset_representation_is_refused(
    #[case] error: OptimizerResetRepresentationError,
    #[case] expected_message: &str,
) {
    // Given: one public reset-representation refusal variant.
    // When: the refusal is formatted and queried for a causal source through std::error::Error.
    let rendered = error.to_string();
    let has_source = error.source().is_some();

    // Then: the formatted message matches the stable contract text and exposes no synthetic source.
    assert_eq!(rendered, expected_message);
    assert!(!has_source);
}
