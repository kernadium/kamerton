//! Typed refusals for educational graph operators.

use core::fmt;

/// One refusal produced before a complete graph-operator result becomes observable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OperatorError {
    /// An operator received a tensor with the wrong rank.
    RankMismatch,
    /// Coupled tensor dimensions do not satisfy an operator's declared relation.
    DimensionMismatch,
    /// Tensors that must have the same complete shape differ.
    ShapeMismatch,
    /// A softmax-cross-entropy class index is not smaller than the output width.
    ClassIndexOutOfRange,
    /// Matrix operands disagree on the shared dimension.
    SharedDimensionMismatch,
    /// RMSNorm epsilon is not finite, positive, and representable in binary32.
    InvalidEpsilon,
    /// Numerical evaluation encountered or produced a nonfinite value.
    NonFiniteValue,
    /// Checked shape, index-width, or complete-result reservation arithmetic exceeded its extent.
    ExtentOverflow,
    /// No unconsumed forward cache entry matches the exact authenticated backward invocation.
    StaleOrMissingCache,
    /// The admitted view, storage data type, or resolved execution profile is unsupported.
    UnsupportedViewOrDType,
    /// The source storage data type has no admitted route to the selected destination.
    UnsupportedSourceDType,
    /// The requested destination storage type disagrees with the resolved execution profile.
    UnsupportedDestinationDType,
    /// The source view cannot be traversed directly by this operator.
    UnsupportedView,
}

impl OperatorError {
    fn message(self) -> &'static str {
        match self {
            Self::RankMismatch
            | Self::DimensionMismatch
            | Self::ShapeMismatch
            | Self::ClassIndexOutOfRange
            | Self::SharedDimensionMismatch => self.shape_message(),
            Self::InvalidEpsilon | Self::NonFiniteValue | Self::ExtentOverflow => {
                self.numeric_message()
            }
            Self::StaleOrMissingCache => {
                "operator forward cache is stale, missing, or already consumed"
            }
            Self::UnsupportedViewOrDType
            | Self::UnsupportedSourceDType
            | Self::UnsupportedDestinationDType
            | Self::UnsupportedView => self.unsupported_message(),
        }
    }

    fn shape_message(self) -> &'static str {
        match self {
            Self::RankMismatch => "operator tensor rank is invalid",
            Self::DimensionMismatch => "operator tensor dimensions are incompatible",
            Self::ShapeMismatch => "operator tensor shapes differ",
            Self::ClassIndexOutOfRange => "softmax-cross-entropy class index is out of range",
            Self::SharedDimensionMismatch => "matrix multiplication shared dimensions differ",
            _ => unreachable!("shape message requested for an unrelated error"),
        }
    }

    fn numeric_message(self) -> &'static str {
        match self {
            Self::InvalidEpsilon => {
                "RMSNorm epsilon must be finite, positive, and representable in binary32"
            }
            Self::NonFiniteValue => "operator value must be finite on every execution route",
            Self::ExtentOverflow => "operator result extent overflowed",
            _ => unreachable!("numeric message requested for an unrelated error"),
        }
    }

    fn unsupported_message(self) -> &'static str {
        match self {
            Self::UnsupportedViewOrDType => "operator view or data type is unsupported",
            Self::UnsupportedSourceDType => "operator source data type is unsupported",
            Self::UnsupportedDestinationDType => "operator destination data type is unsupported",
            Self::UnsupportedView => "operator source view is unsupported",
            _ => unreachable!("unsupported message requested for an unrelated error"),
        }
    }
}

impl fmt::Display for OperatorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message())
    }
}

impl std::error::Error for OperatorError {}
