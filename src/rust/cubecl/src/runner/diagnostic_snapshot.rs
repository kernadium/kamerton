//! Runner-owned rust_cubecl materialization into the shared read-only diagnostic snapshot seam.

mod engine_snapshot;
mod error;
mod optimizer_values;
mod ordinary_optimizer;
mod ordinary_snapshot;
pub(crate) use ordinary_optimizer::OrdinaryOptimizerSnapshot;
pub(crate) use ordinary_snapshot::{
    OrdinaryBackwardSignals, OrdinaryEngineSnapshot, OrdinaryGraphSignals,
};
mod optimizer_snapshot;

#[cfg(test)]
mod when_diagnostics_are_captured_tests;
#[cfg(test)]
mod when_selected_reverse_is_captured_tests;

use crate::engine::{CubeClGraphBackwardResult, CubeClGraphForwardResult};
use crate::runner::CubeClTrainingState;

pub use error::CubeClDiagnosticCaptureError;

use engine_snapshot::CubeClDiagnosticEngineSnapshot;

/// Optional exact runtime evidence retained from one matching graph execution.
///
/// The forward result owns immutable activation handles. A supplied backward result contributes
/// its already-published parameter gradients and, when explicitly selected during reverse,
/// actual retained intermediate gradients and per-row losses. Ordinary reverse leaves those
/// optional fields unavailable. rust_cubecl does not recompute another training graph for diagnostics.
pub struct CubeClDiagnosticRuntimeEvidence<'snapshot> {
    forward: &'snapshot CubeClGraphForwardResult,
    backward: Option<&'snapshot CubeClGraphBackwardResult>,
}

impl<'snapshot> CubeClDiagnosticRuntimeEvidence<'snapshot> {
    /// Binds an immutable forward result and optional matching reverse result.
    #[must_use]
    pub const fn new(
        forward: &'snapshot CubeClGraphForwardResult,
        backward: Option<&'snapshot CubeClGraphBackwardResult>,
    ) -> Self {
        Self { forward, backward }
    }
}

crate::diagnostics::define_diagnostic_snapshot_pair! {
    /// One complete immutable rust_cubecl engine/optimizer diagnostic snapshot pair.
    ///
    /// Construction is the only point at which diagnostics transfers resident values to the host.
    /// The snapshot contains no device handle and cannot mutate the engine, optimizer, cache, or
    /// reset-generation ledger.
    pub struct CubeClDiagnosticSnapshot(CubeClDiagnosticEngineSnapshot);
}

/// Explicitly materializes one read-only rust_cubecl diagnostic snapshot.
///
/// Parameters and optimizer state are transferred from the selected device only for this call.
/// Optional retained activations are transferred only when `runtime_evidence` is present;
/// parameter gradients reuse the already-published backward boundary. All values are captured
/// before the immutable snapshot becomes visible.
///
/// # Errors
///
/// Returns a typed configuration, generation, inventory, device-readback, q8-codec, numeric, or
/// allocation refusal without publishing a partial snapshot.
pub fn capture_diagnostic_snapshot(
    state: &CubeClTrainingState,
    runtime_evidence: Option<CubeClDiagnosticRuntimeEvidence<'_>>,
) -> Result<CubeClDiagnosticSnapshot, CubeClDiagnosticCaptureError> {
    let (forward, backward) = runtime_evidence.map_or((None, None), |evidence| {
        (Some(evidence.forward), evidence.backward)
    });
    let engine = engine_snapshot::capture(state, forward, backward)?;
    let optimizer = optimizer_snapshot::capture(state)?;
    Ok(CubeClDiagnosticSnapshot { engine, optimizer })
}
