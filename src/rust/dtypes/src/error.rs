//! Typed data-type refusals.

use core::fmt;

use super::ElementDataType;

/// One refusal from a frozen data-type boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DataTypeError {
    /// A value is not finite where every route requires finiteness.
    NonFiniteValue {
        /// The representation in which finiteness was checked.
        data_type: ElementDataType,
    },
}

impl fmt::Display for DataTypeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteValue { data_type } => {
                write!(
                    formatter,
                    "{data_type} value must be finite on every execution route"
                )
            }
        }
    }
}

impl std::error::Error for DataTypeError {}
