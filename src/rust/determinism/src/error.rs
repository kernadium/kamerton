//! Shared typed random-number-generation input and materialization refusals.

use core::fmt;

/// One refusal produced by a checked PRNG-001 input or output boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RandomInputError {
    /// A numeric stream identity is not assigned by PRNG-001 or SCEN-001.
    UnassignedStreamId {
        /// The rejected numeric identity.
        stream_id: u64,
    },
    /// Adding a word offset and count overflows unsigned 128-bit arithmetic.
    WordRangeAdditionOverflow,
    /// A word offset is outside the PRNG-001 66-bit domain.
    WordOffsetOutOfRange,
    /// A Philox lane is outside the closed zero-through-three domain.
    LaneOutOfRange {
        /// The rejected lane value.
        lane: u8,
    },
    /// A nonempty word range extends outside the PRNG-001 66-bit domain.
    WordRangeOutOfRange,
    /// The requested word count cannot be represented by one target-native vector.
    OutputLengthOverflow,
    /// The output vector could not reserve the complete validated word count.
    OutputAllocationFailed,
    /// A random matrix ordinal is outside the frozen PRNG-001 initialization domain.
    RandomMatrixOrdinalOutOfRange,
    /// A reset generation or row-major element exceeds the complete neuron reset domain.
    NeuronResetCoordinateOutOfRange,
    /// A sampler attempt is outside the finite PRNG-001 normal window.
    SamplerAttemptOutOfRange,
    /// Checked arithmetic could not produce a registered normal address.
    NormalAddressArithmeticOverflow,
    /// A derived normal address is outside its assigned stream interval.
    NormalStreamOutOfRange,
    /// Every one of the finite 256 normal-sampler candidates was rejected.
    NormalSamplerWindowExhausted,
    /// A strict normal-math operation received a value outside its closed domain.
    StrictNormalMathInputInvalid,
    /// The strict normal-math provider identity differs from the admitted production identity.
    StrictNormalMathProviderIdentityMismatch,
    /// The runtime failed the frozen strict scalar-semantics witness battery.
    StrictScalarSemanticsUnsupported,
    /// An inverse-square-root input is not a positive signed 32-bit integer.
    ParameterScaleInputNotPositive,
    /// A parameter-scale multiplication factor is not positive normal binary32.
    ParameterScaleFactorNotPositiveNormal,
    /// A parameter-scale product is not positive normal binary32.
    ParameterScaleProductOutOfRange,
}

impl fmt::Display for RandomInputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnassignedStreamId { stream_id } => {
                write!(formatter, "stream ID {stream_id:#018x} is not assigned")
            }
            Self::LaneOutOfRange { lane } => {
                write!(
                    formatter,
                    "Philox lane {lane} is outside zero through three"
                )
            }
            Self::NeuronResetCoordinateOutOfRange => formatter.write_str(
                "reset generation or element is outside the PRNG-001 neuron reset domain",
            ),
            Self::WordRangeAdditionOverflow
            | Self::WordOffsetOutOfRange
            | Self::WordRangeOutOfRange
            | Self::OutputLengthOverflow
            | Self::OutputAllocationFailed
            | Self::RandomMatrixOrdinalOutOfRange
            | Self::SamplerAttemptOutOfRange
            | Self::NormalAddressArithmeticOverflow => format_address_error(self, formatter),
            Self::NormalStreamOutOfRange
            | Self::NormalSamplerWindowExhausted
            | Self::StrictNormalMathInputInvalid
            | Self::StrictNormalMathProviderIdentityMismatch
            | Self::StrictScalarSemanticsUnsupported
            | Self::ParameterScaleInputNotPositive
            | Self::ParameterScaleFactorNotPositiveNormal
            | Self::ParameterScaleProductOutOfRange => format_sampling_error(self, formatter),
        }
    }
}

impl std::error::Error for RandomInputError {}

fn format_address_error(
    error: &RandomInputError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let message = match error {
        RandomInputError::WordRangeAdditionOverflow => {
            "word-range addition overflows unsigned 128-bit arithmetic"
        }
        RandomInputError::WordOffsetOutOfRange => {
            "word offset is outside the PRNG-001 66-bit domain"
        }
        RandomInputError::WordRangeOutOfRange => {
            "word range extends beyond the PRNG-001 66-bit domain"
        }
        RandomInputError::OutputLengthOverflow => {
            "word count cannot be represented by one output vector"
        }
        RandomInputError::OutputAllocationFailed => "random-word output allocation failed",
        RandomInputError::RandomMatrixOrdinalOutOfRange => {
            "random matrix ordinal is outside the PRNG-001 normal domain"
        }
        RandomInputError::SamplerAttemptOutOfRange => {
            "sampler attempt is outside the PRNG-001 normal window"
        }
        RandomInputError::NormalAddressArithmeticOverflow => {
            "normal-address arithmetic overflows unsigned 64 bits"
        }
        _ => return Err(fmt::Error),
    };
    formatter.write_str(message)
}

fn format_sampling_error(
    error: &RandomInputError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let message = match error {
        RandomInputError::NormalStreamOutOfRange => {
            "normal stream mapping is outside its registered range"
        }
        RandomInputError::NormalSamplerWindowExhausted => "normal_sampler_window_exhausted",
        RandomInputError::StrictNormalMathInputInvalid => {
            "strict binary32 normal-math input is invalid"
        }
        RandomInputError::StrictNormalMathProviderIdentityMismatch => {
            "strict normal-math provider identity mismatch"
        }
        RandomInputError::StrictScalarSemanticsUnsupported => {
            "runtime failed the strict scalar-semantics witness battery"
        }
        RandomInputError::ParameterScaleInputNotPositive => {
            "inverse-square-root input must be a positive signed 32-bit integer"
        }
        RandomInputError::ParameterScaleFactorNotPositiveNormal => {
            "parameter scale factor must be positive normal binary32"
        }
        RandomInputError::ParameterScaleProductOutOfRange => {
            "parameter scale product must remain positive normal binary32"
        }
        _ => return Err(fmt::Error),
    };
    formatter.write_str(message)
}
