//! Parameter, optimizer-moment, and cohort evidence.

use super::super::{CompletedResetBinary32Payload, CompletedResetBytePayload};

/// Closed raw optimizer-moment schema whose representation is authenticated by validation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetMomentSnapshot {
    representation_id: String,
    binary32: Option<CompletedResetBinary32Payload>,
    codes: Option<CompletedResetBytePayload>,
    scales: Option<CompletedResetBinary32Payload>,
}

impl CompletedResetMomentSnapshot {
    /// Captures the raw representation discriminator and its optional payload members.
    #[must_use]
    pub fn new(
        representation_id: impl Into<String>,
        binary32: Option<CompletedResetBinary32Payload>,
        codes: Option<CompletedResetBytePayload>,
        scales: Option<CompletedResetBinary32Payload>,
    ) -> Self {
        Self {
            representation_id: representation_id.into(),
            binary32,
            codes,
            scales,
        }
    }

    /// Returns the raw closed representation identifier.
    #[must_use]
    pub fn representation_id(&self) -> &str {
        &self.representation_id
    }

    /// Returns the binary32 image when present.
    #[must_use]
    pub const fn binary32(&self) -> Option<&CompletedResetBinary32Payload> {
        self.binary32.as_ref()
    }

    /// Returns the blockwise-q8 code image when present.
    #[must_use]
    pub const fn codes(&self) -> Option<&CompletedResetBytePayload> {
        self.codes.as_ref()
    }

    /// Returns the blockwise-q8 scale image when present.
    #[must_use]
    pub const fn scales(&self) -> Option<&CompletedResetBinary32Payload> {
        self.scales.as_ref()
    }
}

/// One GRAPH-001 parameter and its two raw optimizer moment members.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetParameterSnapshot {
    canonical_name: String,
    dimensions: Box<[u64]>,
    parameter: CompletedResetBinary32Payload,
    first_moment: CompletedResetMomentSnapshot,
    second_moment: CompletedResetMomentSnapshot,
}

impl CompletedResetParameterSnapshot {
    /// Captures one complete graph-ordered parameter entry.
    #[must_use]
    pub fn new(
        canonical_name: impl Into<String>,
        dimensions: &[u64],
        parameter: CompletedResetBinary32Payload,
        first_moment: CompletedResetMomentSnapshot,
        second_moment: CompletedResetMomentSnapshot,
    ) -> Self {
        Self {
            canonical_name: canonical_name.into(),
            dimensions: dimensions.into(),
            parameter,
            first_moment,
            second_moment,
        }
    }

    /// Returns the canonical GRAPH-001 parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    /// Returns the declared tensor dimensions.
    #[must_use]
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }

    /// Returns the exact parameter bit image.
    #[must_use]
    pub const fn parameter(&self) -> &CompletedResetBinary32Payload {
        &self.parameter
    }

    /// Returns the raw first-moment snapshot.
    #[must_use]
    pub const fn first_moment(&self) -> &CompletedResetMomentSnapshot {
        &self.first_moment
    }

    /// Returns the raw second-moment snapshot.
    #[must_use]
    pub const fn second_moment(&self) -> &CompletedResetMomentSnapshot {
        &self.second_moment
    }
}

/// Exact OPT-AGE-001 cohort products plus the independent root update receipt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetCohortSnapshot {
    first_beta_product: CompletedResetBinary32Payload,
    second_beta_product: CompletedResetBinary32Payload,
    update_count: u64,
}

impl CompletedResetCohortSnapshot {
    /// Captures the complete dense cohort-age vectors and update count.
    #[must_use]
    pub const fn new(
        first_beta_product: CompletedResetBinary32Payload,
        second_beta_product: CompletedResetBinary32Payload,
        update_count: u64,
    ) -> Self {
        Self {
            first_beta_product,
            second_beta_product,
            update_count,
        }
    }

    /// Returns the first-beta product vector.
    #[must_use]
    pub const fn first_beta_product(&self) -> &CompletedResetBinary32Payload {
        &self.first_beta_product
    }

    /// Returns the second-beta product vector.
    #[must_use]
    pub const fn second_beta_product(&self) -> &CompletedResetBinary32Payload {
        &self.second_beta_product
    }

    /// Returns the independent optimizer-apply receipt count.
    #[must_use]
    pub const fn update_count(&self) -> u64 {
        self.update_count
    }
}
