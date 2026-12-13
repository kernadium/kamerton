//! Behavior tests for the stable graph-operator refusal surface.

use std::error::Error as _;

use super::OperatorError;

#[test]
fn should_preserve_stable_message_when_graph_operator_is_refused() {
    // Given: one representative of every public operator-refusal variant.
    let cases = [
        (
            OperatorError::RankMismatch,
            "operator tensor rank is invalid",
        ),
        (
            OperatorError::DimensionMismatch,
            "operator tensor dimensions are incompatible",
        ),
        (
            OperatorError::ShapeMismatch,
            "operator tensor shapes differ",
        ),
        (
            OperatorError::ClassIndexOutOfRange,
            "softmax-cross-entropy class index is out of range",
        ),
        (
            OperatorError::SharedDimensionMismatch,
            "matrix multiplication shared dimensions differ",
        ),
        (
            OperatorError::InvalidEpsilon,
            "RMSNorm epsilon must be finite, positive, and representable in binary32",
        ),
        (
            OperatorError::NonFiniteValue,
            "operator value must be finite on every execution route",
        ),
        (
            OperatorError::ExtentOverflow,
            "operator result extent overflowed",
        ),
        (
            OperatorError::StaleOrMissingCache,
            "operator forward cache is stale, missing, or already consumed",
        ),
        (
            OperatorError::UnsupportedViewOrDType,
            "operator view or data type is unsupported",
        ),
        (
            OperatorError::UnsupportedSourceDType,
            "operator source data type is unsupported",
        ),
        (
            OperatorError::UnsupportedDestinationDType,
            "operator destination data type is unsupported",
        ),
        (
            OperatorError::UnsupportedView,
            "operator source view is unsupported",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    let observed = cases.map(|(error, _)| (error.to_string(), error.source().is_none()));

    // Then: messages remain exact and leaf refusals do not invent causal errors.
    let expected = cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed, expected);
}
