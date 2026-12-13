//! Behavior tests for bounded-reader authentication, corruption, resources, and ownership.

use kamerton_contracts::v1::ElementDataType;
use rstest::rstest;

use super::test_support::{KNOWN_SHA256, KNOWN_WIRE};
use super::{
    Binary32PayloadDecodeError, TensorName, TensorPackError, TensorPackResourceBudget,
    TensorRecord, decode_binary32_payload, decode_tensorpack, encode_binary32_payload,
    encode_tensorpack, read_tensorpack_record, tensorpack_sha256,
};

#[test]
fn should_match_frozen_record_when_authenticated_wire_is_decoded() {
    // Given: the independently frozen one-tensor TENSORPACK-001 byte and digest KAT.
    let budget = TensorPackResourceBudget::new(KNOWN_WIRE.len() as u64, 1, 3);

    // When: the bounded reader authenticates and decodes the complete file.
    let observed = decode_tensorpack(&KNOWN_WIRE, KNOWN_SHA256, budget).map(|records| {
        records.first().map(|record| {
            (
                record.name().as_str().to_owned(),
                record.data_type(),
                record.dimensions().to_vec(),
                record.payload().to_vec(),
            )
        })
    });

    // Then: the sole owned record preserves every semantic and payload byte.
    assert_eq!(
        observed,
        Ok(Some((
            String::from("a"),
            ElementDataType::Unsigned8,
            vec![3],
            vec![0, 1, u8::MAX],
        )))
    );
}

#[rstest]
#[case::uppercase_digest(KNOWN_SHA256.to_ascii_uppercase(), TensorPackError::InvalidExpectedSha256)]
#[case::digest_mismatch("0f169b31d519110ad045905786721e2818cfed4f0627fa9729a20ddb97f0b908".to_owned(), TensorPackError::CompleteFileSha256Mismatch)]
fn should_reject_before_parsing_when_complete_file_identity_is_invalid(
    #[case] expected_sha256: String,
    #[case] expected_error: TensorPackError,
) {
    // Given: one valid file paired with an invalid complete-file identity.

    // When: the authentication-first decoder is invoked.
    let observed = decode_tensorpack(&KNOWN_WIRE, &expected_sha256, generous_budget());

    // Then: no record escapes the false containing-boundary fact.
    assert_eq!(observed.err(), Some(expected_error));
}

#[rstest]
#[case::magic(mutate_byte(&KNOWN_WIRE, 0, 0))]
#[case::magic_padding_0(mutate_byte(&KNOWN_WIRE, 12, 1))]
#[case::magic_padding_1(mutate_byte(&KNOWN_WIRE, 13, 1))]
#[case::magic_padding_2(mutate_byte(&KNOWN_WIRE, 14, 1))]
#[case::magic_padding_3(mutate_byte(&KNOWN_WIRE, 15, 1))]
#[case::major_version(mutate_byte(&KNOWN_WIRE, 16, 2))]
#[case::alignment(mutate_byte(&KNOWN_WIRE, 24, 32))]
#[case::file_flags(mutate_byte(&KNOWN_WIRE, 28, 1))]
#[case::empty_name(mutate_byte(&KNOWN_WIRE, 32, 0))]
#[case::dtype_code(mutate_byte(&KNOWN_WIRE, 34, 9))]
#[case::rank(mutate_byte(&KNOWN_WIRE, 35, 9))]
#[case::record_flags(mutate_byte(&KNOWN_WIRE, 36, 1))]
#[case::element_count(mutate_byte(&KNOWN_WIRE, 40, 2))]
#[case::payload_count(mutate_byte(&KNOWN_WIRE, 48, 2))]
#[case::payload_crc32(mutate_byte(&KNOWN_WIRE, 56, 0))]
#[case::reserved(mutate_byte(&KNOWN_WIRE, 60, 1))]
#[case::zero_dimension(mutate_byte(&KNOWN_WIRE, 64, 0))]
#[case::name_grammar(mutate_byte(&KNOWN_WIRE, 72, b'A'))]
#[case::nonzero_padding(mutate_byte(&KNOWN_WIRE, 73, 1))]
#[case::payload_corruption(mutate_byte(&KNOWN_WIRE, 129, 2))]
#[case::trailing_byte([KNOWN_WIRE.as_slice(), &[0]].concat())]
#[case::truncated(KNOWN_WIRE[..KNOWN_WIRE.len() - 1].to_vec())]
fn should_reject_complete_file_when_one_wire_invariant_is_corrupted(#[case] payload: Vec<u8>) {
    // Given: one honestly reauthenticated file with a single adjacent wire corruption.
    let digest = tensorpack_sha256(&payload);

    // When: the complete bounded decoder validates every declared byte.
    let observed = decode_tensorpack(&payload, &digest, generous_budget());

    // Then: the corruption prevents every record from escaping.
    assert!(observed.is_err());
}

#[rstest]
#[case::file(
    TensorPackResourceBudget::new(130, 1, 3),
    TensorPackError::FileResourceBudgetExceeded
)]
#[case::tensor_count(
    TensorPackResourceBudget::new(131, 0, 3),
    TensorPackError::TensorCountResourceBudgetExceeded
)]
#[case::payload(
    TensorPackResourceBudget::new(131, 1, 2),
    TensorPackError::PayloadResourceBudgetExceeded
)]
fn should_reject_before_retention_when_resource_budget_is_exceeded(
    #[case] budget: TensorPackResourceBudget,
    #[case] expected: TensorPackError,
) {
    // Given: a valid file and one caller-selected limit below its declared use.

    // When: the bounded decoder reaches that resource boundary.
    let observed = decode_tensorpack(&KNOWN_WIRE, KNOWN_SHA256, budget);

    // Then: the precise budget refusal occurs before a record is returned.
    assert_eq!(observed, Err(expected));
}

#[test]
fn should_validate_unrequested_payload_when_one_named_record_is_read() {
    // Given: two canonical records whose second payload is corrupt under its retained CRC.
    let encoded = make_two_records().map(|mut bytes| {
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        bytes
    });

    // When: the caller requests only the first record with the corrupted file's honest SHA.
    let observed = encoded.and_then(|bytes| {
        let digest = tensorpack_sha256(&bytes);
        TensorName::parse("a")
            .and_then(|name| read_tensorpack_record(&bytes, &name, &digest, generous_budget()))
    });

    // Then: full-file validation still detects corruption in the unrequested payload.
    assert!(matches!(
        observed,
        Err(TensorPackError::InvalidFormat { .. })
    ));
}

#[test]
fn should_reject_file_when_tensor_names_are_not_strictly_ascending() {
    // Given: a canonical two-record encoding whose second name is changed into a duplicate.
    let mutated = make_two_records().map(|mut bytes| {
        if let Some(offset) = bytes.iter().rposition(|byte| *byte == b'b') {
            bytes[offset] = b'a';
        }
        bytes
    });

    // When: the mutated bytes are honestly reauthenticated and decoded.
    let observed = mutated.and_then(|bytes| {
        let digest = tensorpack_sha256(&bytes);
        decode_tensorpack(&bytes, &digest, generous_budget())
    });

    // Then: duplicate or descending wire names are rejected rather than overwritten.
    assert!(matches!(
        observed,
        Err(TensorPackError::InvalidFormat { .. })
    ));
}

#[test]
fn should_report_absence_when_requested_tensor_is_missing() {
    // Given: a valid one-record file and a different canonical requested name.
    let name = TensorName::parse("b");

    // When: the single-record reader validates the whole file and searches for that name.
    let observed = name.and_then(|name| {
        read_tensorpack_record(&KNOWN_WIRE, &name, KNOWN_SHA256, generous_budget())
    });

    // Then: the exact missing-name refusal is returned after full-file validation.
    assert_eq!(observed, Err(TensorPackError::RequestedTensorMissing));
}

#[test]
fn should_preserve_owned_payload_when_authenticated_input_changes_after_decode() {
    // Given: a caller-owned copy of the frozen authenticated file.
    let mut input = KNOWN_WIRE.to_vec();
    let decoded = decode_tensorpack(&input, KNOWN_SHA256, generous_budget());

    // When: the caller changes the original input after the read completes.
    input[128] = u8::MAX;

    // Then: the decoded record retains an independent owned payload snapshot.
    assert_eq!(
        decoded
            .as_ref()
            .ok()
            .and_then(|records| records.first())
            .map(TensorRecord::payload),
        Some([0, 1, u8::MAX].as_slice())
    );
}

#[test]
fn should_match_known_digest_when_tensorpack_sha256_executes() {
    // Given: the published three-byte SHA-256 known-answer input.

    // When: the TensorPack digest route executes.
    let observed = tensorpack_sha256(b"abc");

    // Then: the digest matches the published lowercase identity exactly.
    assert_eq!(
        observed,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn should_preserve_exact_ieee_bits_when_binary32_payload_round_trips() {
    // Given: normal, signed-zero, and subnormal binary32 values with independent little-endian bytes.
    let expected = [0.0_f32, -0.0_f32, 1.5_f32, -3.25_f32, f32::from_bits(1)];
    let expected_bytes: [u8; 20] = [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0xc0, 0x3f, 0x00, 0x00, 0x50,
        0xc0, 0x01, 0x00, 0x00, 0x00,
    ];

    // When: values are encoded into wire bytes and the literal wire bytes are decoded independently.
    let encoded = encode_binary32_payload(&expected);
    let decoded = decode_binary32_payload(&expected_bytes)
        .map(|values| values.into_iter().map(f32::to_bits).collect::<Vec<_>>());

    // Then: both encoder output and decoder input match exact little-endian IEEE 754 bit patterns.
    assert_eq!(encoded.as_deref(), Ok(expected_bytes.as_slice()));
    assert_eq!(
        decoded,
        Ok(vec![
            0x0000_0000,
            0x8000_0000,
            0x3fc0_0000,
            0xc050_0000,
            0x0000_0001,
        ])
    );
}

#[test]
fn should_reject_unaligned_bytes_when_binary32_payload_is_decoded()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a payload whose byte count is not divisible by four.
    let truncated = [0_u8; 3];

    // When: the shared binary32 payload decoder validates byte alignment.
    let observed = decode_binary32_payload(&truncated);

    // Then: unaligned bytes return the exact typed decode refusal and literal display message.
    let error = observed
        .err()
        .ok_or("unaligned binary32 payload must be refused")?;
    assert_eq!(error, Binary32PayloadDecodeError::UnalignedByteCount);
    assert_eq!(
        error.to_string(),
        "binary32 payload byte count is not four-byte aligned"
    );
    Ok(())
}

#[test]
fn should_refuse_inexact_bfloat16_constant_and_accept_exact_constant()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: an inexact binary32 value (0x3f80_8001, whose nearest-even BF16 is 0x3f81),
    // a non-finite value, and an exact BF16-representable constant (0x3f81_0000).
    let inexact = f32::from_bits(0x3f80_8001);
    let exact = f32::from_bits(0x3f81_0000);

    // When: building uniform BF16 fixture records for each value.
    let refused_inexact = crate::test_support::filled_numeric_record("x", &[2], "bf16", inexact);
    let refused_nan = crate::test_support::filled_numeric_record("x", &[2], "bf16", f32::NAN);
    let accepted = crate::test_support::filled_numeric_record("x", &[2], "bf16", exact)?;

    // Then: inexact and non-finite inputs are explicitly refused, while the exact constant
    // encodes with its exact little-endian bfloat16 bytes.
    assert!(matches!(
        refused_inexact,
        Err(TensorPackError::InvalidFormat { .. })
    ));
    assert!(matches!(
        refused_nan,
        Err(TensorPackError::InvalidFormat { .. })
    ));
    assert_eq!(accepted.data_type(), ElementDataType::BFloat16);
    assert_eq!(accepted.payload(), &[0x81, 0x3f, 0x81, 0x3f]);
    Ok(())
}

fn make_two_records() -> Result<Vec<u8>, TensorPackError> {
    TensorName::parse("a").and_then(|first_name| {
        TensorName::parse("b").and_then(|second_name| {
            TensorRecord::new(first_name, ElementDataType::Unsigned8, vec![1], vec![1]).and_then(
                |first| {
                    TensorRecord::new(second_name, ElementDataType::Unsigned8, vec![1], vec![2])
                        .and_then(|second| encode_tensorpack(vec![first, second]))
                },
            )
        })
    })
}

fn mutate_byte(source: &[u8], offset: usize, value: u8) -> Vec<u8> {
    let mut mutated = source.to_vec();
    mutated[offset] = value;
    mutated
}

const fn generous_budget() -> TensorPackResourceBudget {
    TensorPackResourceBudget::new(1 << 20, 64, 1 << 18)
}
