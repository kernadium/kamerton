//! Shared optimizer-state checkpoint encoding; developer comparison export is test-only.

mod encoding;
#[cfg(all(test, feature = "cpu"))]
pub(crate) use encoding::detected_export_failure;
mod error;
pub(crate) use encoding::materialize_optimizer_state_tensorpack;
pub use error::BurnOptimizerComparisonExportError;
#[cfg(test)]
mod test_export;
#[cfg(test)]
pub use test_export::{BurnOptimizerComparisonExport, export_optimizer_step_for_comparison};

fn copy_dimensions(dimensions: &[u64]) -> Result<Vec<u64>, BurnOptimizerComparisonExportError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(dimensions.len())
        .map_err(|_error| BurnOptimizerComparisonExportError::AllocationFailed)?;
    result.extend_from_slice(dimensions);
    Ok(result)
}

fn copy_text(value: &str) -> Result<String, BurnOptimizerComparisonExportError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| BurnOptimizerComparisonExportError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
