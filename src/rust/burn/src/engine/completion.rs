//! Completion primitive synchronizing Burn `Transaction` boundaries on one shared wait path.

use burn::tensor::{ExecutionError, TensorData, Transaction};
use std::{fmt, sync::Arc};

/// Completion primitive awaited by shipping Burn `train` and `forward` execution paths.
///
/// Production installs [`DirectBurnCompletion`] (`Transaction::try_execute`). Delayed-completion
/// controls inject a wrapped completion primitive into the same shipping `InitializedBurnEngine`
/// so shipping and test builds execute the exact same wait/acknowledgment path.
pub(crate) trait BurnCompletionPrimitive: Send + Sync {
    fn complete_transaction(
        &self,
        transaction: Transaction,
    ) -> Result<Vec<TensorData>, ExecutionError>;
}

struct DirectBurnCompletion;

impl BurnCompletionPrimitive for DirectBurnCompletion {
    fn complete_transaction(
        &self,
        transaction: Transaction,
    ) -> Result<Vec<TensorData>, ExecutionError> {
        transaction.try_execute()
    }
}

/// Engine-owned slot holding the completion primitive consumed by shipping Burn wait sites.
#[derive(Clone)]
pub(crate) struct BurnCompletionSlot(Arc<dyn BurnCompletionPrimitive>);

impl Default for BurnCompletionSlot {
    fn default() -> Self {
        Self(Arc::new(DirectBurnCompletion))
    }
}

impl fmt::Debug for BurnCompletionSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BurnCompletionSlot(..)")
    }
}

impl BurnCompletionSlot {
    pub(crate) fn complete_transaction(
        &self,
        transaction: Transaction,
    ) -> Result<Vec<TensorData>, ExecutionError> {
        self.0.complete_transaction(transaction)
    }

    #[cfg(test)]
    pub(crate) fn from_primitive(primitive: Arc<dyn BurnCompletionPrimitive>) -> Self {
        Self(primitive)
    }
}
