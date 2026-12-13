//! Runner-owned rust_burn materialization into the shared read-only diagnostic snapshot seam.

mod backward_signals;
mod engine_snapshot;
mod error;
mod optimizer_snapshot;
mod runtime_signals;

#[cfg(all(test, feature = "rocm"))]
mod when_diagnostics_are_inspected_tests;
#[cfg(all(test, feature = "rocm"))]
mod when_reset_plans_are_proposed_tests;

use crate::diagnostics::DiagnosticInspectionRequest;
use kamerton_configuration::AdmittedConfiguration;

use crate::runner::BurnTrainingState;

use engine_snapshot::BurnDiagnosticEngineSnapshot;
pub(crate) use engine_snapshot::BurnPrivateForwardCapture;

pub use error::BurnDiagnosticCaptureError;

kamerton_diagnostics::define_diagnostic_snapshot_pair! {
    /// One complete immutable rust_burn parameter-and-optimizer diagnostic snapshot.
    ///
    /// Construction is the only point at which this adapter transfers resident values to the host.
    /// The snapshot contains no Burn tensor or device handle and cannot mutate the engine, optimizer,
    /// or one-use forward authority. The explicit diagnostic-retention forward may contribute actual
    /// current-generation activation stores; ordinary/resident forward never selects that retention.
    /// Intermediate VJP and per-sample-loss sources remain explicit no-evidence, not recomputed values.
    pub struct BurnDiagnosticSnapshot(BurnDiagnosticEngineSnapshot);
}

/// Explicitly materializes one read-only rust_burn diagnostic snapshot.
///
/// Parameters, optimizer state and any opt-in retained forward stores cross the device boundary
/// only for this call. A consumed or absent forward tape supplies no activation evidence. The adapter
/// authenticates configuration, parameter generation, canonical inventory, shapes, dtypes,
/// finite values, q8 codebooks, and the optimizer update-count receipt before returning either
/// immutable snapshot. Ordinary forward, backward, and optimizer execution remain resident.
///
/// # Errors
///
/// Returns a typed configuration, generation, inventory, device-readback, q8-codec, numeric, or
/// allocation refusal without publishing a partial snapshot.
pub fn capture_diagnostic_snapshot(
    state: &BurnTrainingState,
) -> Result<BurnDiagnosticSnapshot, BurnDiagnosticCaptureError> {
    let engine = engine_snapshot::capture(state)?;
    let optimizer = optimizer_snapshot::capture(state)?;
    Ok(BurnDiagnosticSnapshot { engine, optimizer })
}

/// Private engine fixture capture; it does not select the pending framework-autodiff policy.
pub(crate) fn capture_private_forward(
    configuration: &AdmittedConfiguration,
    engine: &crate::InitializedBurnEngine,
    forward: &crate::BurnGraphForwardResult,
) -> Result<BurnPrivateForwardCapture, BurnDiagnosticCaptureError> {
    engine_snapshot::capture_private_forward(configuration, engine, forward)
}

/// Joins already-produced reverse values with that exact producer's immutable forward snapshot.
pub(crate) fn capture_private_backward(
    configuration: &AdmittedConfiguration,
    engine: &crate::InitializedBurnEngine,
    forward: &crate::BurnGraphForwardResult,
    backward: &crate::BurnGraphBackwardResult,
    captured: BurnPrivateForwardCapture,
) -> Result<kamerton_diagnostics::DiagnosticInspection, BurnDiagnosticCaptureError> {
    let snapshot = engine_snapshot::capture_private_backward(
        configuration,
        engine,
        forward,
        backward,
        captured,
    )?;
    kamerton_diagnostics::inspect(DiagnosticInspectionRequest::new(
        configuration,
        &snapshot,
        None,
    ))
    .map_err(Into::into)
}
