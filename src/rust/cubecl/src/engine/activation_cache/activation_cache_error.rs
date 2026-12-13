//! Typed refusals of activation-cache export and restoration.

use std::fmt;

use super::CubeClGraphForwardError;

/// One refusal while exporting or restoring rust_cubecl's persisted activation cache.
#[derive(Debug)]
pub enum CubeClActivationCacheError {
    /// Export found no live unconsumed forward authority, or restoration found one outstanding.
    ForwardAuthority,
    /// A tensor record is missing, extra, or differs from the inventory in name, dtype or shape.
    Inventory,
    /// A metadata record is malformed, or names another schema, snapshot type, protocol, numeric
    /// mode or invocation sequence.
    Metadata,
    /// The cache binds another configuration or parameter generation than the restoring engine.
    Binding,
    /// A retained or restored tensor refused a device transfer or the forward state's own rules.
    Forward(CubeClGraphForwardError),
}

impl From<CubeClGraphForwardError> for CubeClActivationCacheError {
    fn from(value: CubeClGraphForwardError) -> Self {
        Self::Forward(value)
    }
}

impl fmt::Display for CubeClActivationCacheError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForwardAuthority => {
                formatter.write_str("activation cache needs exactly the one live forward authority")
            }
            Self::Inventory => formatter.write_str("activation cache inventory differs"),
            Self::Metadata => formatter.write_str("activation cache metadata differs"),
            Self::Binding => formatter
                .write_str("activation cache binds another configuration or parameter generation"),
            Self::Forward(error) => write!(formatter, "activation cache state refused: {error}"),
        }
    }
}

impl std::error::Error for CubeClActivationCacheError {}
