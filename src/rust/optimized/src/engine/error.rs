//! Typed optimized-engine refusals without route substitution.

use core::fmt;

/// A refused input, state, allocation, or numerical operation.
#[derive(Debug)]
pub enum EngineError {
    /// Invalid dimensions, role inventory, or addressing.
    Shape,
    /// A requested allocation or checked extent cannot be represented.
    Allocation,
    /// A compute input or result is nonfinite.
    NonFinite,
    /// A caller-supplied byte or generation authority differs.
    Authority,
    /// Backward has no current, unconsumed forward state.
    ForwardState,
    /// The loss target does not match its configuration.
    Target,
    /// A supplied execution identity is not this implemented route.
    Execution,
    /// Actual internal work completion differs from the engine's graph invariant.
    ExecutionInvariant,
    /// The configuration leaf refused its values.
    Configuration(kamerton_configuration::ConfigurationError),
    /// Canonical host parameter initialization refused.
    Initialization(kamerton_host_parameters::ParameterInitializationError),
    /// Canonical host parameter persistence refused.
    Parameters(kamerton_host_parameters::EngineStateError),
    /// A numerical microkernel refused.
    Kernel(crate::kernels::KernelError),
    /// A canonical TensorPack value refused.
    TensorPack(kamerton_tensorpack::TensorPackError),
    /// The frozen PRNG or strict scalar provider refused.
    Random(kamerton_determinism::RandomInputError),
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "optimized CPU engine refused: {self:?}")
    }
}

impl std::error::Error for EngineError {}

macro_rules! from_leaf {
    ($kind:ident, $type:path) => {
        impl From<$type> for EngineError {
            fn from(value: $type) -> Self {
                Self::$kind(value)
            }
        }
    };
}

from_leaf!(Configuration, kamerton_configuration::ConfigurationError);
from_leaf!(
    Initialization,
    kamerton_host_parameters::ParameterInitializationError
);
from_leaf!(Parameters, kamerton_host_parameters::EngineStateError);
from_leaf!(Kernel, crate::kernels::KernelError);
from_leaf!(TensorPack, kamerton_tensorpack::TensorPackError);
from_leaf!(Random, kamerton_determinism::RandomInputError);
