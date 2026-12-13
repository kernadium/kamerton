//! Shared allocation metadata descriptors and initial fills for resident optimizer state.

use kamerton_contracts::v1::{ElementDataType, TensorShape};

/// Exact scalar fill admitted while constructing fresh OPT-STATE-001 state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptimizerStateInitialValue {
    /// Positive binary32 zero.
    PositiveZeroBinary32,
    /// Positive binary32 one.
    PositiveOneBinary32,
    /// OPT-STATE-001 signed first-moment codebook entry for positive zero.
    FirstMomentPositiveZeroCode,
    /// OPT-STATE-001 unsigned second-moment code for fresh zero-scale blocks.
    SecondMomentZeroCode,
    /// Unsigned 64-bit zero.
    ZeroUnsigned64,
}

impl OptimizerStateInitialValue {
    /// Returns the exact storage element dtype matching this initial fill.
    #[must_use]
    pub const fn data_type(self) -> ElementDataType {
        match self {
            Self::PositiveZeroBinary32 | Self::PositiveOneBinary32 => ElementDataType::Binary32,
            Self::FirstMomentPositiveZeroCode | Self::SecondMomentZeroCode => {
                ElementDataType::Unsigned8
            }
            Self::ZeroUnsigned64 => ElementDataType::Unsigned64,
        }
    }
}

/// Immutable semantic descriptor for one OPT-STATE-001 resident tensor.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerStateTensorDescriptor {
    canonical_name: String,
    shape: TensorShape,
    data_type: ElementDataType,
}

impl OptimizerStateTensorDescriptor {
    /// Owns one canonical record name, logical shape, and element data type.
    #[must_use]
    pub const fn new(
        canonical_name: String,
        shape: TensorShape,
        data_type: ElementDataType,
    ) -> Self {
        Self {
            canonical_name,
            shape,
            data_type,
        }
    }

    /// Returns the exact OPT-STATE-001 record name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    /// Returns the exact logical shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the exact storage dtype.
    #[must_use]
    pub const fn data_type(&self) -> ElementDataType {
        self.data_type
    }
}
