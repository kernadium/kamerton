//! Parameter-element mapping onto the existing rust_burn OPT-AGE-001 cohort layout.

use kamerton_configuration::{ModelConfiguration, ParameterShapeDescriptor};
use kamerton_contracts::v1::TensorShape;
use kamerton_diagnostics::DiagnosticNumericSeries;

use super::super::BurnDiagnosticCaptureError;
use crate::optimizer::{OptimizerCohortBroadcast, cohort_slice};

pub(super) fn parameter_products(
    model: &ModelConfiguration,
    descriptor: &ParameterShapeDescriptor,
    first_products: &[f32],
    second_products: &[f32],
) -> Result<(DiagnosticNumericSeries, DiagnosticNumericSeries), BurnDiagnosticCaptureError> {
    let slice = cohort_slice(model, descriptor)?;
    let count = usize::try_from(descriptor.shape().element_count())
        .map_err(|_error| BurnDiagnosticCaptureError::StateMismatch)?;
    let mut first = reserve_values(count)?;
    let mut second = reserve_values(count)?;
    for element in 0..count {
        let local = cohort_member(
            descriptor.shape(),
            slice.broadcast(),
            slice.count(),
            element,
        )?;
        let cohort = slice
            .start()
            .checked_add(local)
            .ok_or(BurnDiagnosticCaptureError::StateMismatch)?;
        first.push(f64::from(
            *first_products
                .get(cohort)
                .ok_or(BurnDiagnosticCaptureError::StateMismatch)?,
        ));
        second.push(f64::from(
            *second_products
                .get(cohort)
                .ok_or(BurnDiagnosticCaptureError::StateMismatch)?,
        ));
    }
    Ok((
        DiagnosticNumericSeries::new(&first).map_err(|error| {
            BurnDiagnosticCaptureError::numeric_refusal(error, &first, "first beta product")
        })?,
        DiagnosticNumericSeries::new(&second).map_err(|error| {
            BurnDiagnosticCaptureError::numeric_refusal(error, &second, "second beta product")
        })?,
    ))
}

fn cohort_member(
    shape: &TensorShape,
    broadcast: OptimizerCohortBroadcast,
    cohort_count: usize,
    element: usize,
) -> Result<usize, BurnDiagnosticCaptureError> {
    match (shape.dimensions(), broadcast) {
        ([length], OptimizerCohortBroadcast::Vector)
            if usize::try_from(*length).ok() == Some(cohort_count) =>
        {
            Ok(element)
        }
        ([rows, columns], OptimizerCohortBroadcast::Rows)
            if usize::try_from(*rows).ok() == Some(cohort_count) =>
        {
            let columns = usize::try_from(*columns)
                .map_err(|_error| BurnDiagnosticCaptureError::StateMismatch)?;
            element
                .checked_div(columns)
                .ok_or(BurnDiagnosticCaptureError::StateMismatch)
        }
        ([rows, columns], OptimizerCohortBroadcast::Columns)
            if usize::try_from(*columns).ok() == Some(cohort_count) =>
        {
            let columns = usize::try_from(*columns)
                .map_err(|_error| BurnDiagnosticCaptureError::StateMismatch)?;
            element
                .checked_rem(columns)
                .ok_or(BurnDiagnosticCaptureError::StateMismatch)
        }
        _ => Err(BurnDiagnosticCaptureError::StateMismatch),
    }
}

fn reserve_values(count: usize) -> Result<Vec<f64>, BurnDiagnosticCaptureError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_error| BurnDiagnosticCaptureError::AllocationFailed)?;
    Ok(result)
}
