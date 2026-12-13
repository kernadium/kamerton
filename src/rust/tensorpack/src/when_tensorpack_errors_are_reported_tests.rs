//! Behavior tests for the stable TensorPack refusal surface.

use std::error::Error as _;

use super::{Binary32PayloadDecodeError, Binary32PayloadEncodeError, TensorPackError};

#[test]
fn should_preserve_stable_message_when_tensorpack_record_is_refused() {
    // Given: one representative of every public TensorPack record-refusal variant.
    let cases = [
        (
            TensorPackError::UnknownElementDataTypeCode { unknown_code: 255 },
            "element data-type code 255 is not registered",
        ),
        (TensorPackError::EmptyName, "tensor name must not be empty"),
        (
            TensorPackError::NameTooLong { byte_count: 513 },
            "tensor name has 513 bytes; v1 permits at most 512",
        ),
        (
            TensorPackError::InvalidNameGrammar,
            "tensor name is outside the canonical ASCII grammar",
        ),
        (
            TensorPackError::RankTooLarge { rank: 9 },
            "tensor rank 9 exceeds the v1 maximum of 8",
        ),
        (
            TensorPackError::ZeroDimension { axis: 2 },
            "non-scalar tensor dimension 2 is zero",
        ),
        (
            TensorPackError::ElementCountOverflow,
            "tensor shape element count overflows u64",
        ),
        (
            TensorPackError::PayloadByteCountOverflow,
            "tensor payload byte count overflows u64",
        ),
        (
            TensorPackError::PayloadByteCountMismatch {
                expected: 4,
                actual: 3,
            },
            "tensor payload byte count is 3; shape and data type require 4",
        ),
        (
            TensorPackError::DuplicateTensorName,
            "duplicate TensorPack tensor names are forbidden",
        ),
        (
            TensorPackError::TensorCountOverflow,
            "TensorPack tensor count overflows u32",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    let observed = observe_tensorpack_refusals(&cases);

    // Then: messages remain exact and leaf refusals do not invent causal errors.
    let expected = cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed, expected);
}

#[test]
fn should_preserve_stable_message_when_tensorpack_codec_is_refused() {
    // Given: one representative of every public TensorPack codec-refusal variant.
    let cases = [
        (
            TensorPackError::EncodedByteCountOverflow,
            "encoded TensorPack byte count overflows usize",
        ),
        (
            TensorPackError::EncodedBufferAllocationFailed,
            "encoded TensorPack buffer allocation failed",
        ),
        (
            TensorPackError::InvalidExpectedSha256,
            "expected digest must be lowercase SHA-256",
        ),
        (
            TensorPackError::CompleteFileSha256Mismatch,
            "complete-file TensorPack SHA-256 mismatch",
        ),
        (
            TensorPackError::FileResourceBudgetExceeded,
            "TensorPack exceeds the file resource budget",
        ),
        (
            TensorPackError::TensorCountResourceBudgetExceeded,
            "tensor count exceeds the resource budget",
        ),
        (
            TensorPackError::PayloadResourceBudgetExceeded,
            "TensorPack exceeds the total-payload resource budget",
        ),
        (
            TensorPackError::InvalidFormat { reason: "fixture" },
            "TensorPack format is invalid: fixture",
        ),
        (
            TensorPackError::DecodedBufferAllocationFailed,
            "decoded TensorPack buffer allocation failed",
        ),
        (
            TensorPackError::RequestedTensorMissing,
            "requested TensorPack tensor is absent",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    let observed = observe_tensorpack_refusals(&cases);

    // Then: messages remain exact and leaf refusals do not invent causal errors.
    let expected = cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed, expected);
}

#[test]
fn should_preserve_stable_message_when_binary32_payload_codec_is_refused() {
    // Given: every public refusal variant for binary32 payload encoding and decoding.
    let encode_cases = [
        (
            Binary32PayloadEncodeError::ByteCountOverflow,
            "encoded binary32 payload byte count overflows usize",
        ),
        (
            Binary32PayloadEncodeError::AllocationFailed,
            "encoded binary32 payload buffer allocation failed",
        ),
    ];
    let decode_cases = [
        (
            Binary32PayloadDecodeError::UnalignedByteCount,
            "binary32 payload byte count is not four-byte aligned",
        ),
        (
            Binary32PayloadDecodeError::AllocationFailed,
            "decoded binary32 payload buffer allocation failed",
        ),
    ];

    // When: each payload refusal is rendered through its public Error implementation.
    let observed_encode = encode_cases
        .each_ref()
        .map(|(error, _)| (error.to_string(), error.source().is_none()));
    let observed_decode = decode_cases
        .each_ref()
        .map(|(error, _)| (error.to_string(), error.source().is_none()));

    // Then: every variant produces its exact message and exposes no synthetic source error.
    let expected_encode = encode_cases.map(|(_, message)| (message.to_owned(), true));
    let expected_decode = decode_cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed_encode, expected_encode);
    assert_eq!(observed_decode, expected_decode);
}

fn observe_tensorpack_refusals<const N: usize>(
    cases: &[(TensorPackError, &'static str); N],
) -> [(String, bool); N] {
    cases
        .each_ref()
        .map(|(error, _)| (error.to_string(), error.source().is_none()))
}
