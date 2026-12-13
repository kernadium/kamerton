//! Typed backend-free `TensorPack` value-construction refusals.

use core::fmt;

/// One refusal produced while encoding binary32 values into little-endian payload bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Binary32PayloadEncodeError {
    /// The encoded byte count overflows `usize`.
    ByteCountOverflow,
    /// The encoded payload buffer could not be reserved completely.
    AllocationFailed,
}

impl fmt::Display for Binary32PayloadEncodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ByteCountOverflow => "encoded binary32 payload byte count overflows usize",
            Self::AllocationFailed => "encoded binary32 payload buffer allocation failed",
        })
    }
}

impl std::error::Error for Binary32PayloadEncodeError {}

/// One refusal produced while decoding little-endian binary32 payload bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Binary32PayloadDecodeError {
    /// The payload byte count is not four-byte aligned.
    UnalignedByteCount,
    /// The decoded value buffer could not be reserved completely.
    AllocationFailed,
}

impl fmt::Display for Binary32PayloadDecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::UnalignedByteCount => "binary32 payload byte count is not four-byte aligned",
            Self::AllocationFailed => "decoded binary32 payload buffer allocation failed",
        })
    }
}

impl std::error::Error for Binary32PayloadDecodeError {}

/// One refusal produced during dependency-free `TensorPack` value construction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TensorPackError {
    /// An element data-type code is outside the closed v1 wire table.
    UnknownElementDataTypeCode {
        /// The rejected one-byte code.
        unknown_code: u8,
    },
    /// A tensor name is empty.
    EmptyName,
    /// A tensor name exceeds the v1 byte limit.
    NameTooLong {
        /// The observed strict UTF-8 byte count.
        byte_count: usize,
    },
    /// A tensor name is outside the canonical ASCII grammar.
    InvalidNameGrammar,
    /// A tensor rank exceeds the v1 limit.
    RankTooLarge {
        /// The observed number of dimensions.
        rank: usize,
    },
    /// One non-scalar dimension is zero.
    ZeroDimension {
        /// The zero-based axis containing the zero dimension.
        axis: usize,
    },
    /// The checked product of dimensions does not fit in `u64`.
    ElementCountOverflow,
    /// The checked element-count-by-data-type-width product does not fit in `u64`.
    PayloadByteCountOverflow,
    /// The owned payload extent does not match the exact shape and data-type width.
    PayloadByteCountMismatch {
        /// The required payload extent.
        expected: u64,
        /// The supplied payload extent.
        actual: u64,
    },
    /// A complete writer input contains the same canonical name more than once.
    DuplicateTensorName,
    /// The number of records cannot be represented by the v1 `u32` header field.
    TensorCountOverflow,
    /// The complete encoded extent cannot be represented by the current target's `usize`.
    EncodedByteCountOverflow,
    /// The output buffer could not reserve the complete preflighted extent.
    EncodedBufferAllocationFailed,
    /// The caller-supplied complete-file digest is not 64 lowercase hexadecimal digits.
    InvalidExpectedSha256,
    /// The authenticated complete-file digest does not match the supplied identity.
    CompleteFileSha256Mismatch,
    /// The input exceeds the caller-selected complete-file resource budget.
    FileResourceBudgetExceeded,
    /// The declared tensor count exceeds the caller-selected resource budget.
    TensorCountResourceBudgetExceeded,
    /// The sum of declared tensor payloads exceeds the caller-selected resource budget.
    PayloadResourceBudgetExceeded,
    /// A fixed-width field, count, order, padding, checksum, or extent is noncanonical.
    InvalidFormat {
        /// Stable description of the failed wire invariant.
        reason: &'static str,
    },
    /// The decoded-record collection or payload could not be reserved completely.
    DecodedBufferAllocationFailed,
    /// A requested canonical tensor name is absent from the fully validated file.
    RequestedTensorMissing,
}

impl fmt::Display for TensorPackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownElementDataTypeCode { unknown_code } => {
                write!(
                    formatter,
                    "element data-type code {unknown_code} is not registered"
                )
            }
            Self::NameTooLong { byte_count } => {
                write!(
                    formatter,
                    "tensor name has {byte_count} bytes; v1 permits at most 512"
                )
            }
            Self::RankTooLarge { rank } => {
                write!(formatter, "tensor rank {rank} exceeds the v1 maximum of 8")
            }
            Self::ZeroDimension { axis } => {
                write!(formatter, "non-scalar tensor dimension {axis} is zero")
            }
            Self::PayloadByteCountMismatch { expected, actual } => write!(
                formatter,
                "tensor payload byte count is {actual}; shape and data type require {expected}"
            ),
            Self::InvalidFormat { reason } => {
                write!(formatter, "TensorPack format is invalid: {reason}")
            }
            Self::EmptyName
            | Self::InvalidNameGrammar
            | Self::ElementCountOverflow
            | Self::PayloadByteCountOverflow
            | Self::DuplicateTensorName
            | Self::TensorCountOverflow
            | Self::EncodedByteCountOverflow
            | Self::EncodedBufferAllocationFailed => format_structure_error(self, formatter),
            Self::InvalidExpectedSha256
            | Self::CompleteFileSha256Mismatch
            | Self::FileResourceBudgetExceeded
            | Self::TensorCountResourceBudgetExceeded
            | Self::PayloadResourceBudgetExceeded
            | Self::DecodedBufferAllocationFailed
            | Self::RequestedTensorMissing => format_boundary_error(self, formatter),
        }
    }
}

impl std::error::Error for TensorPackError {}

fn format_structure_error(
    error: &TensorPackError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let message = match error {
        TensorPackError::EmptyName => "tensor name must not be empty",
        TensorPackError::InvalidNameGrammar => "tensor name is outside the canonical ASCII grammar",
        TensorPackError::ElementCountOverflow => "tensor shape element count overflows u64",
        TensorPackError::PayloadByteCountOverflow => "tensor payload byte count overflows u64",
        TensorPackError::DuplicateTensorName => "duplicate TensorPack tensor names are forbidden",
        TensorPackError::TensorCountOverflow => "TensorPack tensor count overflows u32",
        TensorPackError::EncodedByteCountOverflow => {
            "encoded TensorPack byte count overflows usize"
        }
        TensorPackError::EncodedBufferAllocationFailed => {
            "encoded TensorPack buffer allocation failed"
        }
        _ => return Err(fmt::Error),
    };
    formatter.write_str(message)
}

fn format_boundary_error(
    error: &TensorPackError,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let message = match error {
        TensorPackError::InvalidExpectedSha256 => "expected digest must be lowercase SHA-256",
        TensorPackError::CompleteFileSha256Mismatch => "complete-file TensorPack SHA-256 mismatch",
        TensorPackError::FileResourceBudgetExceeded => {
            "TensorPack exceeds the file resource budget"
        }
        TensorPackError::TensorCountResourceBudgetExceeded => {
            "tensor count exceeds the resource budget"
        }
        TensorPackError::PayloadResourceBudgetExceeded => {
            "TensorPack exceeds the total-payload resource budget"
        }
        TensorPackError::DecodedBufferAllocationFailed => {
            "decoded TensorPack buffer allocation failed"
        }
        TensorPackError::RequestedTensorMissing => "requested TensorPack tensor is absent",
        _ => return Err(fmt::Error),
    };
    formatter.write_str(message)
}
