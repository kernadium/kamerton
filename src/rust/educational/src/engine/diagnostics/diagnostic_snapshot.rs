//! Engine-owned immutable raw read-only snapshot interfaces; no diagnostics dependency.

/// One immutable native matrix captured from actual stored graph values.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeDiagnosticMatrix {
    pub(in crate::engine) rows: usize,
    pub(in crate::engine) columns: usize,
    pub(in crate::engine) values: Box<[f64]>,
}

impl NativeDiagnosticMatrix {
    /// Returns the positive captured row extent.
    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.rows
    }
    /// Returns the positive captured column extent.
    #[must_use]
    pub const fn column_count(&self) -> usize {
        self.columns
    }
    /// Borrows exact immutable widened stored values.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Opaque engine-owned copies; runner bridges these values to the diagnostic consumer port.
#[derive(Clone, Debug)]
pub struct NativeDiagnosticSnapshot {
    pub(crate) configuration: String,
    pub(crate) generation: String,
    pub(crate) identity: String,
    pub(crate) parameters: Box<[Box<[f64]>]>,
    pub(crate) gradients: Box<[Box<[f64]>]>,
    pub(crate) activations: Box<[NativeDiagnosticMatrix]>,
    pub(crate) gates: Box<[NativeDiagnosticMatrix]>,
    pub(crate) layers: Box<[NativeDiagnosticMatrix]>,
    pub(crate) neuron_gradients: Box<[NativeDiagnosticMatrix]>,
    pub(crate) layer_gradients: Box<[NativeDiagnosticMatrix]>,
    pub(crate) losses: Option<Box<[f64]>>,
}
