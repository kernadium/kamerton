//! Runner-owned refusals from graph, parameter and optimizer composition.

use crate::engine::EngineError;
use core::fmt;

/// A failed host-owner join; graph-only errors retain their original representation.
#[derive(Debug)]
pub enum CompositionError {
    /// A pure graph or parameter mechanism refused.
    Graph(EngineError),
    /// A transaction, generation or input authority differs.
    Authority,
    /// Optimizer state construction refused.
    Optimizer(kamerton_host_optimizer::OptimizerStateError),
    /// Optimizer apply refused.
    Step(kamerton_host_optimizer::OptimizerStepError),
    /// Optimizer state persistence refused.
    State(kamerton_host_optimizer::OptimizerStateCodecError),
    /// Optimizer reset refused.
    Reset(kamerton_host_optimizer::OptimizerResetError),
}

impl fmt::Display for CompositionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => error.fmt(formatter),
            _ => write!(formatter, "optimized CPU engine refused: {self:?}"),
        }
    }
}

impl std::error::Error for CompositionError {}

macro_rules! from_leaf {
    ($kind:ident, $type:path) => {
        impl From<$type> for CompositionError {
            fn from(value: $type) -> Self {
                Self::$kind(value)
            }
        }
    };
}

from_leaf!(Graph, EngineError);
from_leaf!(Optimizer, kamerton_host_optimizer::OptimizerStateError);
from_leaf!(Step, kamerton_host_optimizer::OptimizerStepError);
from_leaf!(State, kamerton_host_optimizer::OptimizerStateCodecError);
from_leaf!(Reset, kamerton_host_optimizer::OptimizerResetError);

impl From<kamerton_configuration::ConfigurationError> for CompositionError {
    fn from(value: kamerton_configuration::ConfigurationError) -> Self {
        Self::Graph(value.into())
    }
}

impl From<kamerton_host_parameters::EngineStateError> for CompositionError {
    fn from(value: kamerton_host_parameters::EngineStateError) -> Self {
        Self::Graph(value.into())
    }
}

impl From<kamerton_host_optimizer::NeuronResetGenerationLedgerError> for CompositionError {
    fn from(value: kamerton_host_optimizer::NeuronResetGenerationLedgerError) -> Self {
        Self::State(value.into())
    }
}
