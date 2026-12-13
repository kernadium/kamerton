//! Shared diagnostic-metric lookup helpers for Burn and CubeCL inspection tests.

use std::error::Error;

use crate::{DiagnosticInspection, DiagnosticMetric, DiagnosticRawValue};

/// Finds one metric matching `subject` and `field_suffix` in `inspection`.
///
/// # Errors
///
/// Returns `missing_message` when no metric matches.
pub fn find_diagnostic_metric<'inspection>(
    inspection: &'inspection DiagnosticInspection,
    subject: &str,
    field_suffix: &str,
    missing_message: &'static str,
) -> Result<&'inspection DiagnosticMetric, Box<dyn Error>> {
    inspection
        .metrics()
        .iter()
        .find(|metric| {
            metric.subject_id().canonical_identity() == subject
                && metric.field().field_id().ends_with(field_suffix)
        })
        .ok_or_else(|| missing_message.into())
}

/// Extracts exact IEEE-754 binary64 bits from every finite raw value of `metric`.
///
/// # Errors
///
/// Returns an error if `metric` has no raw numbers or contains a non-finite-number component.
pub fn diagnostic_finite_bits(metric: &DiagnosticMetric) -> Result<Vec<u64>, Box<dyn Error>> {
    let numbers = metric.raw_numbers().ok_or("metric has no raw numbers")?;
    numbers
        .values()
        .iter()
        .map(|value| match value {
            DiagnosticRawValue::FiniteNumber(number) => Ok(number.to_bits()),
            DiagnosticRawValue::UnsignedCount(_) => Err("metric component is not finite".into()),
        })
        .collect()
}
