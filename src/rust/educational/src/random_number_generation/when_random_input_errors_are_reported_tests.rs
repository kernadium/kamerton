//! Behavior tests for the stable PRNG refusal surface.

use std::error::Error as _;

use super::RandomInputError;

#[test]
fn should_preserve_stable_message_when_random_address_is_refused() {
    // Given: one representative of every public PRNG address-refusal variant.
    let cases = [
        (
            RandomInputError::UnassignedStreamId { stream_id: 0x2a },
            "stream ID 0x000000000000002a is not assigned",
        ),
        (
            RandomInputError::WordRangeAdditionOverflow,
            "word-range addition overflows unsigned 128-bit arithmetic",
        ),
        (
            RandomInputError::WordOffsetOutOfRange,
            "word offset is outside the PRNG-001 66-bit domain",
        ),
        (
            RandomInputError::LaneOutOfRange { lane: 4 },
            "Philox lane 4 is outside zero through three",
        ),
        (
            RandomInputError::WordRangeOutOfRange,
            "word range extends beyond the PRNG-001 66-bit domain",
        ),
        (
            RandomInputError::OutputLengthOverflow,
            "word count cannot be represented by one output vector",
        ),
        (
            RandomInputError::OutputAllocationFailed,
            "random-word output allocation failed",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    let observed = observe_random_input_refusals(&cases);

    // Then: messages remain exact and leaf refusals do not invent causal errors.
    let expected = cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed, expected);
}

#[test]
fn should_preserve_stable_message_when_random_sample_is_refused() {
    // Given: one representative of every public sampling-refusal variant.
    let cases = [
        (
            RandomInputError::RandomMatrixOrdinalOutOfRange,
            "random matrix ordinal is outside the PRNG-001 normal domain",
        ),
        (
            RandomInputError::SamplerAttemptOutOfRange,
            "sampler attempt is outside the PRNG-001 normal window",
        ),
        (
            RandomInputError::NormalAddressArithmeticOverflow,
            "normal-address arithmetic overflows unsigned 64 bits",
        ),
        (
            RandomInputError::NormalStreamOutOfRange,
            "normal stream mapping is outside its registered range",
        ),
        (
            RandomInputError::NormalSamplerWindowExhausted,
            "normal_sampler_window_exhausted",
        ),
        (
            RandomInputError::StrictNormalMathInputInvalid,
            "strict binary32 normal-math input is invalid",
        ),
        (
            RandomInputError::StrictNormalMathProviderIdentityMismatch,
            "strict normal-math provider identity mismatch",
        ),
        (
            RandomInputError::StrictScalarSemanticsUnsupported,
            "runtime failed the strict scalar-semantics witness battery",
        ),
        (
            RandomInputError::ParameterScaleInputNotPositive,
            "inverse-square-root input must be a positive signed 32-bit integer",
        ),
        (
            RandomInputError::ParameterScaleFactorNotPositiveNormal,
            "parameter scale factor must be positive normal binary32",
        ),
        (
            RandomInputError::ParameterScaleProductOutOfRange,
            "parameter scale product must remain positive normal binary32",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    let observed = observe_random_input_refusals(&cases);

    // Then: messages remain exact and leaf refusals do not invent causal errors.
    let expected = cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed, expected);
}

fn observe_random_input_refusals<const N: usize>(
    cases: &[(RandomInputError, &'static str); N],
) -> [(String, bool); N] {
    cases
        .each_ref()
        .map(|(error, _)| (error.to_string(), error.source().is_none()))
}
