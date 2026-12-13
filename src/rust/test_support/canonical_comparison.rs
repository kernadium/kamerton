//! Test-only Rust-family transport to the ONE canonical judge; no producing numerical implementation.

use kamerton_contracts::v1::ProtocolJsonValue;
use std::path::Path;

#[path = "canonical_comparison/authentication.rs"]
mod authentication;
#[path = "canonical_comparison/graph.rs"]
mod graph;
#[path = "canonical_comparison/optimizer.rs"]
mod optimizer;
#[path = "canonical_comparison/optimizer_elementary.rs"]
mod optimizer_elementary;
#[path = "canonical_comparison/transport.rs"]
pub(crate) mod transport;
pub(crate) use optimizer_elementary::{
    compare_optimizer_elementary_with_interpreter, optimizer_elementary_request_sha256,
};
#[path = "canonical_comparison/result.rs"]
mod result;
pub(crate) use result::{require_graph_results, require_optimizer_result};

/// Sends phase01 graph stores to the existing canonical judge without producing numerical work.
///
/// # Errors
/// Refuses missing interpreter, source/fixture authentication or invalid judge response.
pub(crate) fn compare_graph(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    forward: &[u8],
    backward: &[u8],
) -> Result<ProtocolJsonValue, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    graph::compare_graph_phase(
        manifest_reference,
        numeric_mode,
        "phase01",
        forward,
        backward,
        &root.join(".venv/bin/python"),
    )
}

/// Uses the existing repository-local interpreter for the canonical optimizer judge.
///
/// # Errors
/// Refuses missing interpreter, source/fixture authentication or invalid judge response.
pub(crate) fn compare_optimizer(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    apply_number: u64,
    members: &[Vec<u8>; 4],
) -> Result<ProtocolJsonValue, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    optimizer::compare_optimizer_with_mode(
        manifest_reference,
        numeric_mode,
        apply_number,
        members,
        transport::OptimizerComparisonScope::WholeAsset,
        &root.join(".venv/bin/python"),
    )
}
