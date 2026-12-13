//! Opaque allocation-root identities for tensor alias observations.

use core::fmt;
use std::sync::Arc;

use super::{Tensor, TensorElement};

/// One crate-private retained allocation identity suitable for engine-owned lifecycle records.
#[derive(Clone)]
pub(crate) struct RetainedStorageIdentity(Arc<()>);

impl RetainedStorageIdentity {
    pub(super) fn new(identity: &Arc<()>) -> Self {
        Self(Arc::clone(identity))
    }
}

impl fmt::Debug for RetainedStorageIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RetainedStorageIdentity(..)")
    }
}

impl PartialEq for RetainedStorageIdentity {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for RetainedStorageIdentity {}

/// One opaque identity token tied to the lifetime and element type of an owned allocation root.
#[derive(Clone, Copy)]
pub struct StorageIdentity<'storage, Element: TensorElement> {
    storage_owner: &'storage Tensor<Element>,
}

impl<'storage, Element: TensorElement> StorageIdentity<'storage, Element> {
    /// Creates an identity only from the complete owning tensor retained by a validated view.
    ///
    /// This constructor is intentionally confined to the data-type facade. The public view
    /// admission route is owner-mediated, so a caller cannot pass a rebased subslice here.
    pub(super) const fn new(storage_owner: &'storage Tensor<Element>) -> Self {
        Self { storage_owner }
    }
}

impl<Element: TensorElement> fmt::Debug for StorageIdentity<'_, Element> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("StorageIdentity(..)")
    }
}

impl<Element: TensorElement> PartialEq for StorageIdentity<'_, Element> {
    fn eq(&self, other: &Self) -> bool {
        core::ptr::eq(self.storage_owner, other.storage_owner)
    }
}

impl<Element: TensorElement> Eq for StorageIdentity<'_, Element> {}
