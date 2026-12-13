//! Pure ordered composition of ordinary semantic dispatch.

use core::fmt;
use std::collections::BTreeSet;

use kamerton_contracts::v1::EngineRequest;

use super::super::{DispatchSelection, RequestDispatchError, dispatch};

/// Finite implementation bound for one resident ordered batch.
const MAXIMUM_ITEM_COUNT: usize = 1024;

/// Strong stable identity retained for every batch item.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct OrderedBatchItemId(Box<str>);

impl OrderedBatchItemId {
    /// Admits one 1-through-128-character ASCII batch identity.
    ///
    /// # Errors
    ///
    /// Returns [`OrderedBatchError::NoncanonicalItemId`] when the value is empty, too long, or
    /// contains a character outside ASCII letters, digits, `.`, `_`, `:`, and `-`.
    pub fn new(value: impl Into<Box<str>>) -> Result<Self, OrderedBatchError> {
        let value = value.into();
        if is_item_id(&value) {
            Ok(Self(value))
        } else {
            Err(OrderedBatchError::NoncanonicalItemId)
        }
    }

    /// Returns the exact admitted identity.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for OrderedBatchItemId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One owned ordinary request bound only to [`dispatch()`].
#[derive(Clone, Debug)]
pub struct OrderedBatchItem {
    item_id: OrderedBatchItemId,
    request: EngineRequest,
}

impl OrderedBatchItem {
    /// Binds one admitted identity to one owned ordinary request.
    #[must_use]
    pub fn new(item_id: OrderedBatchItemId, request: EngineRequest) -> Self {
        Self { item_id, request }
    }

    /// Returns the stable item identity.
    #[must_use]
    pub const fn item_id(&self) -> &OrderedBatchItemId {
        &self.item_id
    }

    /// Returns the exact owned ordinary request.
    #[must_use]
    pub const fn request(&self) -> &EngineRequest {
        &self.request
    }
}

/// Closed disposition for one item in a revision-one ordered batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrderedBatchItemDisposition {
    /// The ordinary dispatch operation selected a route.
    ExecutedSuccess,
    /// The ordinary dispatch operation returned a typed refusal.
    ExecutedFailure,
    /// A preceding dispatch refusal stopped this item before dispatch.
    NotRunAfterFailure,
    /// The separate cancellation operation stopped this item before dispatch.
    CancelledBeforeExecution,
}

/// Exact typed outcome for one identity-preserving ordered-batch row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrderedBatchItemOutcome {
    /// Exact result returned by the ordinary [`dispatch()`] operation.
    Executed(Result<DispatchSelection, RequestDispatchError>),
    /// The item was retained but not dispatched after an earlier refusal.
    NotRunAfterFailure,
    /// The item was retained but not dispatched after cooperative cancellation.
    CancelledBeforeExecution,
}

impl OrderedBatchItemOutcome {
    /// Returns the closed disposition derived from this outcome.
    #[must_use]
    pub const fn disposition(self) -> OrderedBatchItemDisposition {
        match self {
            Self::Executed(Ok(_)) => OrderedBatchItemDisposition::ExecutedSuccess,
            Self::Executed(Err(_)) => OrderedBatchItemDisposition::ExecutedFailure,
            Self::NotRunAfterFailure => OrderedBatchItemDisposition::NotRunAfterFailure,
            Self::CancelledBeforeExecution => OrderedBatchItemDisposition::CancelledBeforeExecution,
        }
    }

    /// Returns the exact standalone dispatch result when this item was run.
    #[must_use]
    pub const fn dispatch_result(self) -> Option<Result<DispatchSelection, RequestDispatchError>> {
        match self {
            Self::Executed(result) => Some(result),
            Self::NotRunAfterFailure | Self::CancelledBeforeExecution => None,
        }
    }
}

/// One stable identity and its exact batch outcome.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OrderedBatchItemResult {
    item_id: OrderedBatchItemId,
    outcome: OrderedBatchItemOutcome,
}

impl OrderedBatchItemResult {
    /// Returns the original stable item identity.
    #[must_use]
    pub const fn item_id(&self) -> &OrderedBatchItemId {
        &self.item_id
    }

    /// Returns the exact typed item outcome.
    #[must_use]
    pub const fn outcome(&self) -> OrderedBatchItemOutcome {
        self.outcome
    }

    /// Returns the closed disposition derived from the item outcome.
    #[must_use]
    pub const fn disposition(&self) -> OrderedBatchItemDisposition {
        self.outcome.disposition()
    }
}

/// Complete immutable result with exactly one ordered row per request item.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OrderedBatchResult {
    items: Box<[OrderedBatchItemResult]>,
}

impl OrderedBatchResult {
    /// Returns every identity-preserving result row in request order.
    #[must_use]
    pub fn items(&self) -> &[OrderedBatchItemResult] {
        &self.items
    }
}

/// One all-or-nothing ordered-batch admission failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrderedBatchError {
    /// An item identity violates the closed identity grammar.
    NoncanonicalItemId,
    /// A resident ordered batch may not be empty.
    EmptyBatch,
    /// A resident ordered batch exceeds its finite implementation bound.
    ItemLimitExceeded,
    /// Two items claim the same stable identity.
    DuplicateItemId,
}

impl fmt::Display for OrderedBatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoncanonicalItemId => formatter.write_str("batch item identity is not canonical"),
            Self::EmptyBatch => formatter.write_str("ordered batch must be nonempty"),
            Self::ItemLimitExceeded => formatter.write_str("ordered batch item limit was exceeded"),
            Self::DuplicateItemId => formatter.write_str("batch item identities must be unique"),
        }
    }
}

impl std::error::Error for OrderedBatchError {}

/// Runs a finite list of ordinary requests through semantic dispatch in exact input order.
///
/// Admission validates the complete batch before any item is dispatched. Each successful row
/// preserves the exact result of calling [`dispatch()`] on that item alone. The first refusal is
/// retained and stops all later work; every later identity remains present as
/// [`OrderedBatchItemOutcome::NotRunAfterFailure`]. Cancellation and artifact publication remain
/// separate runner operations.
///
/// # Errors
///
/// Returns a typed batch-level refusal for an empty or oversized batch or duplicate item IDs.
pub fn run_ordered_batch(
    items: &[OrderedBatchItem],
) -> Result<OrderedBatchResult, OrderedBatchError> {
    validate_batch(items)?;
    let mut stopped = false;
    let results = items
        .iter()
        .map(|item| {
            let outcome = dispatch_or_stop(item, &mut stopped);
            OrderedBatchItemResult {
                item_id: item.item_id.clone(),
                outcome,
            }
        })
        .collect::<Vec<_>>()
        .into_boxed_slice();
    Ok(OrderedBatchResult { items: results })
}

fn validate_batch(items: &[OrderedBatchItem]) -> Result<(), OrderedBatchError> {
    if items.is_empty() {
        return Err(OrderedBatchError::EmptyBatch);
    }
    if items.len() > MAXIMUM_ITEM_COUNT {
        return Err(OrderedBatchError::ItemLimitExceeded);
    }
    let mut identities = BTreeSet::new();
    if items
        .iter()
        .any(|item| !identities.insert(item.item_id.as_str()))
    {
        return Err(OrderedBatchError::DuplicateItemId);
    }
    Ok(())
}

fn dispatch_or_stop(item: &OrderedBatchItem, stopped: &mut bool) -> OrderedBatchItemOutcome {
    if *stopped {
        return OrderedBatchItemOutcome::NotRunAfterFailure;
    }
    let result = dispatch(&item.request, |selection| selection);
    *stopped = result.is_err();
    OrderedBatchItemOutcome::Executed(result)
}

fn is_item_id(value: &str) -> bool {
    let bytes = value.as_bytes();
    (1..=128).contains(&bytes.len())
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b':' | b'-'))
}
