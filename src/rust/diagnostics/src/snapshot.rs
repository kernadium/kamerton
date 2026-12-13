//! Diagnostics-owned immutable values and read-only consumer ports.

mod identity;
#[cfg(test)]
mod when_snapshot_identity_is_captured_tests;

pub use identity::{
    CapturedDiagnosticOptimizerSnapshot, DiagnosticOptimizerIdentity, DiagnosticSnapshotIdentity,
    MATRIX_VALUES_SERIES_IDENTITY,
};

use super::DiagnosticError;

/// Closed per-neuron signal identities consumed by inspection formulas.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticNeuronSignal {
    /// Gated activation for one residual block.
    Activation,
    /// Gradient of loss with respect to that gated activation.
    Gradient,
    /// Gate preactivation before the sigmoid/SiLU operation.
    GatePreactivation,
}

/// Closed per-layer signal identities consumed by inspection formulas.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagnosticLayerSignal {
    /// Residual output, or final normalized activation for the final layer row.
    Activation,
    /// Gradient arriving at the layer output.
    ActivationGradient,
}

/// Immutable, nonempty, finite binary64 values used only by diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagnosticNumericSeries {
    values: Box<[f64]>,
}

impl DiagnosticNumericSeries {
    /// Captures a private immutable copy of finite values.
    ///
    /// # Errors
    ///
    /// Returns [`DiagnosticError::InvalidNumericSeries`] for empty or non-finite input and
    /// [`DiagnosticError::AllocationFailed`] when private storage cannot be reserved.
    pub fn new(values: &[f64]) -> Result<Self, DiagnosticError> {
        Self::from_finite_iter(values.iter().copied())
    }

    /// Captures a private immutable copy of finite binary32 values promoted to binary64.
    ///
    /// # Errors
    ///
    /// Returns [`DiagnosticError::InvalidNumericSeries`] for empty or non-finite input and
    /// [`DiagnosticError::AllocationFailed`] when private storage cannot be reserved.
    pub fn from_binary32(values: &[f32]) -> Result<Self, DiagnosticError> {
        Self::from_finite_iter(values.iter().map(|value| f64::from(*value)))
    }

    fn from_finite_iter(
        values: impl ExactSizeIterator<Item = f64>,
    ) -> Result<Self, DiagnosticError> {
        if values.len() == 0 {
            return Err(DiagnosticError::InvalidNumericSeries);
        }
        let mut captured = Vec::new();
        captured
            .try_reserve_exact(values.len())
            .map_err(|_| DiagnosticError::AllocationFailed)?;
        for value in values {
            if !value.is_finite() {
                return Err(DiagnosticError::InvalidNumericSeries);
            }
            captured.push(value);
        }
        Ok(Self {
            values: captured.into_boxed_slice(),
        })
    }

    /// Returns the immutable captured values.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Returns the captured element count.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns whether this validated series is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub(crate) fn value(&self, index: usize) -> Result<f64, DiagnosticError> {
        self.values
            .get(index)
            .copied()
            .ok_or(DiagnosticError::SnapshotShapeMismatch("series coordinate"))
    }
}

/// Immutable row-major binary64 matrix with explicit positive extents.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagnosticNumericMatrix {
    row_count: usize,
    column_count: usize,
    values: DiagnosticNumericSeries,
}

impl DiagnosticNumericMatrix {
    /// Captures one private row-major matrix snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`DiagnosticError`] unless both extents are positive, their checked product equals
    /// `values.len()`, and every captured value is finite.
    pub fn new(
        row_count: usize,
        column_count: usize,
        values: &[f64],
    ) -> Result<Self, DiagnosticError> {
        let element_count = row_count
            .checked_mul(column_count)
            .ok_or(DiagnosticError::InvalidNumericMatrix)?;
        if row_count == 0 || column_count == 0 || element_count != values.len() {
            return Err(DiagnosticError::InvalidNumericMatrix);
        }
        Ok(Self {
            row_count,
            column_count,
            values: DiagnosticNumericSeries::new(values)?,
        })
    }

    /// Returns the positive row count.
    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Returns the positive column count.
    #[must_use]
    pub const fn column_count(&self) -> usize {
        self.column_count
    }

    /// Returns the complete immutable row-major value series.
    #[must_use]
    pub const fn values(&self) -> &DiagnosticNumericSeries {
        &self.values
    }

    pub(crate) fn value(
        &self,
        row_index: usize,
        column_index: usize,
    ) -> Result<f64, DiagnosticError> {
        if row_index >= self.row_count || column_index >= self.column_count {
            return Err(DiagnosticError::SnapshotShapeMismatch("matrix coordinate"));
        }
        let index = row_index
            .checked_mul(self.column_count)
            .and_then(|value| value.checked_add(column_index))
            .ok_or(DiagnosticError::SnapshotShapeMismatch("matrix coordinate"))?;
        self.values.value(index)
    }
}

/// Immutable decoded logical optimizer evidence for one parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagnosticOptimizerParameterSnapshot {
    first_moment: DiagnosticNumericSeries,
    second_moment: DiagnosticNumericSeries,
    first_beta_product: DiagnosticNumericSeries,
    second_beta_product: DiagnosticNumericSeries,
    uses_blockwise_q8: bool,
}

impl DiagnosticOptimizerParameterSnapshot {
    /// Captures equal-length moments and per-element cohort products.
    ///
    /// # Errors
    ///
    /// Returns [`DiagnosticError::InvalidOptimizerParameterSnapshot`] unless second moments are
    /// nonnegative and both product series lie in the closed unit interval.
    pub fn new(
        first_moment: DiagnosticNumericSeries,
        second_moment: DiagnosticNumericSeries,
        first_beta_product: DiagnosticNumericSeries,
        second_beta_product: DiagnosticNumericSeries,
        uses_blockwise_q8: bool,
    ) -> Result<Self, DiagnosticError> {
        let element_count = first_moment.len();
        if second_moment.len() != element_count
            || first_beta_product.len() != element_count
            || second_beta_product.len() != element_count
        {
            return Err(DiagnosticError::InvalidOptimizerParameterSnapshot);
        }
        for element_index in 0..element_count {
            let second = second_moment.value(element_index)?;
            let first_product = first_beta_product.value(element_index)?;
            let second_product = second_beta_product.value(element_index)?;
            if second < 0.0
                || !(0.0..=1.0).contains(&first_product)
                || !(0.0..=1.0).contains(&second_product)
            {
                return Err(DiagnosticError::InvalidOptimizerParameterSnapshot);
            }
        }
        Ok(Self {
            first_moment,
            second_moment,
            first_beta_product,
            second_beta_product,
            uses_blockwise_q8,
        })
    }

    /// Returns the immutable decoded first moment.
    #[must_use]
    pub const fn first_moment(&self) -> &DiagnosticNumericSeries {
        &self.first_moment
    }

    /// Returns the immutable decoded second moment.
    #[must_use]
    pub const fn second_moment(&self) -> &DiagnosticNumericSeries {
        &self.second_moment
    }

    /// Returns the immutable first cohort beta product per parameter element.
    #[must_use]
    pub const fn first_beta_product(&self) -> &DiagnosticNumericSeries {
        &self.first_beta_product
    }

    /// Returns the immutable second cohort beta product per parameter element.
    #[must_use]
    pub const fn second_beta_product(&self) -> &DiagnosticNumericSeries {
        &self.second_beta_product
    }

    /// Returns whether this parameter uses blockwise-q8 moment storage.
    #[must_use]
    pub const fn uses_blockwise_q8(&self) -> bool {
        self.uses_blockwise_q8
    }
}

/// Diagnostics-owned read-only port implemented by an engine snapshot adapter.
pub trait ReadOnlyDiagnosticEngineSnapshot {
    /// Returns the authenticated configuration identity.
    fn configuration_sha256(&self) -> &str;
    /// Returns the parameter-generation identity.
    fn parameter_generation_id(&self) -> &str;
    /// Returns the complete engine-snapshot identity.
    fn snapshot_identity_sha256(&self) -> &str;
    /// Returns one complete parameter gradient when retained.
    fn parameter_gradient(&self, parameter_index: usize) -> Option<&DiagnosticNumericSeries>;
    /// Returns one loss per batch row when retained.
    fn per_sample_losses(&self) -> Option<&DiagnosticNumericSeries>;
    /// Returns one layer signal matrix when retained.
    fn layer_signal(
        &self,
        layer_ordinal: usize,
        signal: DiagnosticLayerSignal,
    ) -> Option<&DiagnosticNumericMatrix>;
    /// Returns one block-neuron signal matrix when retained.
    fn neuron_signal(
        &self,
        block_number: usize,
        signal: DiagnosticNeuronSignal,
    ) -> Option<&DiagnosticNumericMatrix>;
    /// Returns one complete parameter when retained.
    fn parameter(&self, parameter_index: usize) -> Option<&DiagnosticNumericSeries>;
}

/// Diagnostics-owned read-only port implemented by an optimizer snapshot adapter.
pub trait ReadOnlyDiagnosticOptimizerSnapshot {
    /// Returns the authenticated configuration identity.
    fn configuration_sha256(&self) -> &str;
    /// Returns the closed optimizer-variant identifier.
    fn optimizer_variant_id(&self) -> &str;
    /// Returns the parameter-generation identity.
    fn parameter_generation_id(&self) -> &str;
    /// Returns the complete optimizer-snapshot identity.
    fn snapshot_identity_sha256(&self) -> &str;
    /// Returns the authenticated signed first-moment codebook when retained.
    fn first_moment_codebook(&self) -> Option<&DiagnosticNumericSeries>;
    /// Returns decoded logical state for one parameter when retained.
    fn parameter_state(
        &self,
        parameter_index: usize,
    ) -> Option<&DiagnosticOptimizerParameterSnapshot>;
}
