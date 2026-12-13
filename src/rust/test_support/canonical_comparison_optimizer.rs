//! Test-only Rust-family optimizer transport to the ONE canonical judge.

use kamerton_contracts::v1::ProtocolJsonValue;
use std::path::Path;

#[path = "canonical_comparison/authentication.rs"]
mod authentication;
#[path = "canonical_comparison/optimizer.rs"]
mod optimizer;
#[path = "canonical_comparison/optimizer_elementary.rs"]
mod optimizer_elementary;
#[path = "canonical_comparison/transport.rs"]
mod transport;
pub(crate) use optimizer_elementary::{
    compare_optimizer_elementary_with_interpreter, optimizer_elementary_request_sha256,
};
#[path = "canonical_comparison/result.rs"]
mod result;
#[cfg(feature = "qualification")]
pub(crate) use result::require_optimizer_result;

/// Sends actual optimizer members to the canonical whole-asset judge through `interpreter`.
///
/// # Errors
/// Refuses missing interpreter, source/fixture authentication or invalid judge response.
pub(crate) fn compare_optimizer_with_interpreter(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    apply_number: u64,
    members: &[Vec<u8>; 4],
    interpreter: &Path,
) -> Result<ProtocolJsonValue, String> {
    optimizer::compare_optimizer_with_mode(
        manifest_reference,
        numeric_mode,
        apply_number,
        members,
        transport::OptimizerComparisonScope::WholeAsset,
        interpreter,
    )
}
