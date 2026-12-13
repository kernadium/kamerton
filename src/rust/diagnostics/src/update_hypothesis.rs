//! Read-only AdamW t+1 hypotheses used by diagnostic formulas.

use kamerton_configuration::OptimizerConfiguration;

use super::evaluation::FormulaRequest;
use super::{DiagnosticError, DiagnosticNumericSeries, DiagnosticOptimizerParameterSnapshot};

pub(crate) struct HypotheticalUpdate {
    pub(crate) updates: DiagnosticNumericSeries,
    pub(crate) next_first_moments: DiagnosticNumericSeries,
}

pub(crate) fn create(
    request: &FormulaRequest<'_>,
    parameter_index: usize,
) -> Result<Option<HypotheticalUpdate>, DiagnosticError> {
    let Some(optimizer_configuration) = request.configuration.optimizer_configuration() else {
        return Ok(None);
    };
    let Some(optimizer_snapshot) = request.optimizer_snapshot else {
        return Ok(None);
    };
    let Some(gradient) = request.engine_snapshot.parameter_gradient(parameter_index) else {
        return Ok(None);
    };
    let Some(optimizer_state) = optimizer_snapshot.parameter_state(parameter_index) else {
        return Ok(None);
    };
    require_parameter_extent(request, parameter_index, gradient)?;
    authenticate_optimizer_state(request, parameter_index, optimizer_state)?;
    form_hypothesis(optimizer_configuration, gradient, optimizer_state).map(Some)
}

pub(crate) fn optimizer_state<'snapshot>(
    request: &'snapshot FormulaRequest<'_>,
    parameter_index: usize,
) -> Result<Option<&'snapshot DiagnosticOptimizerParameterSnapshot>, DiagnosticError> {
    let Some(optimizer_snapshot) = request.optimizer_snapshot else {
        return Ok(None);
    };
    let Some(state) = optimizer_snapshot.parameter_state(parameter_index) else {
        return Ok(None);
    };
    authenticate_optimizer_state(request, parameter_index, state)?;
    Ok(Some(state))
}

pub(crate) fn require_parameter_extent(
    request: &FormulaRequest<'_>,
    parameter_index: usize,
    values: &DiagnosticNumericSeries,
) -> Result<(), DiagnosticError> {
    let descriptor = request.parameter_plan.descriptor(
        u64::try_from(parameter_index).map_err(|_| DiagnosticError::ParameterExtentMismatch)?,
    )?;
    if values.len() as u64 != descriptor.shape().element_count() {
        return Err(DiagnosticError::ParameterExtentMismatch);
    }
    Ok(())
}

fn authenticate_optimizer_state(
    request: &FormulaRequest<'_>,
    parameter_index: usize,
    state: &DiagnosticOptimizerParameterSnapshot,
) -> Result<(), DiagnosticError> {
    require_parameter_extent(request, parameter_index, state.first_moment())?;
    require_parameter_extent(request, parameter_index, state.second_moment())?;
    require_parameter_extent(request, parameter_index, state.first_beta_product())?;
    require_parameter_extent(request, parameter_index, state.second_beta_product())
}

fn form_hypothesis(
    configuration: &OptimizerConfiguration,
    gradient: &DiagnosticNumericSeries,
    state: &DiagnosticOptimizerParameterSnapshot,
) -> Result<HypotheticalUpdate, DiagnosticError> {
    let mut updates = Vec::new();
    let mut next_first_moments = Vec::new();
    updates
        .try_reserve_exact(gradient.len())
        .map_err(|_| DiagnosticError::AllocationFailed)?;
    next_first_moments
        .try_reserve_exact(gradient.len())
        .map_err(|_| DiagnosticError::AllocationFailed)?;
    let beta_one = f64::from(configuration.beta_one());
    let beta_two = f64::from(configuration.beta_two());
    for element_index in 0..gradient.len() {
        let gradient_value = gradient.value(element_index)?;
        let next_first = beta_one * state.first_moment().value(element_index)?
            + (1.0 - beta_one) * gradient_value;
        let next_second = beta_two * state.second_moment().value(element_index)?
            + (1.0 - beta_two) * gradient_value * gradient_value;
        let first_correction = 1.0 - state.first_beta_product().value(element_index)? * beta_one;
        let second_correction = 1.0 - state.second_beta_product().value(element_index)? * beta_two;
        if first_correction <= 0.0 || second_correction <= 0.0 || next_second < 0.0 {
            return Err(DiagnosticError::InvalidBiasCorrection);
        }
        next_first_moments.push(next_first);
        updates.push(
            f64::from(configuration.learning_rate()) * (next_first / first_correction)
                / ((next_second / second_correction).sqrt()
                    + f64::from(configuration.optimizer_epsilon())),
        );
    }
    Ok(HypotheticalUpdate {
        updates: DiagnosticNumericSeries::new(&updates)?,
        next_first_moments: DiagnosticNumericSeries::new(&next_first_moments)?,
    })
}
