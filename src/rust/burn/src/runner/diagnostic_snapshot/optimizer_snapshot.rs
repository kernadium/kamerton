//! rust_burn optimizer snapshot capture over one explicit resident-state readback.

use kamerton_configuration::ParameterShapePlan;
use kamerton_diagnostics::{
    CapturedDiagnosticOptimizerSnapshot, DiagnosticOptimizerIdentity,
    DiagnosticOptimizerParameterSnapshot,
};

mod cohort;
mod readback;

use super::BurnDiagnosticCaptureError;
use crate::runner::BurnTrainingState;

use cohort::parameter_products;
use readback::{
    AuthenticatedCodebooks, authenticated_codebooks, capture_moment, next_data, read_binary32,
    read_unsigned64, readback_transaction, series,
};

pub(super) fn capture(
    state: &BurnTrainingState,
) -> Result<CapturedDiagnosticOptimizerSnapshot, BurnDiagnosticCaptureError> {
    let optimizer_configuration = state
        .configuration()
        .optimizer_configuration()
        .ok_or(BurnDiagnosticCaptureError::ConfigurationMismatch)?;
    let resident = state.optimizer_state();
    if resident.optimizer_variant() != optimizer_configuration.optimizer_variant()
        || resident.parameter_generation_id() != state.engine().parameter_generation_id().as_str()
    {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let plan = ParameterShapePlan::new(state.configuration().model_configuration());
    let expected_parameters = usize::try_from(plan.parameter_count())
        .map_err(|_error| BurnDiagnosticCaptureError::StateMismatch)?;
    if resident.parameter_states().len() != expected_parameters {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let codebooks = authenticated_codebooks(resident)?;
    let (transaction, expected_tensors) = readback_transaction(resident)?;
    let data = transaction
        .try_execute()
        .map_err(|error| BurnDiagnosticCaptureError::Runtime {
            detail: format!("{error:?}"),
        })?;
    if data.len() != expected_tensors {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let mut data = data.into_iter();
    let ages = resident.cohort_ages();
    let first_products = read_binary32(ages.first_beta_product(), next_data(&mut data)?)?;
    let second_products = read_binary32(ages.second_beta_product(), next_data(&mut data)?)?;
    let update_count = read_unsigned64(ages.update_count(), next_data(&mut data)?)?;
    let expected_cohorts = usize::try_from(ages.cohort_count())
        .map_err(|_error| BurnDiagnosticCaptureError::StateMismatch)?;
    if first_products.len() != expected_cohorts
        || second_products.len() != expected_cohorts
        || update_count != ages.update_count_value()
    {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let parameter_states = capture_parameter_states(
        state,
        &plan,
        expected_parameters,
        &mut data,
        codebooks.as_ref(),
        &first_products,
        &second_products,
    )?;
    if data.next().is_some() {
        return Err(BurnDiagnosticCaptureError::StateMismatch);
    }
    let first_moment_codebook = codebooks
        .as_ref()
        .map(|codebooks| series(codebooks.first()))
        .transpose()?;
    CapturedDiagnosticOptimizerSnapshot::new(
        DiagnosticOptimizerIdentity {
            role: "kamerton.burn-diagnostic-optimizer-snapshot/v1",
            configuration_sha256: state.configuration().configuration_sha256(),
            parameter_generation_id: resident.parameter_generation_id(),
            optimizer_variant_id: resident.optimizer_variant().identifier(),
        },
        Some(update_count),
        first_moment_codebook,
        parameter_states,
    )
    .map_err(|_error| BurnDiagnosticCaptureError::AllocationFailed)
}

fn capture_parameter_states(
    state: &BurnTrainingState,
    plan: &ParameterShapePlan,
    expected_parameters: usize,
    data: &mut impl Iterator<Item = burn::tensor::TensorData>,
    codebooks: Option<&AuthenticatedCodebooks>,
    first_products: &[f32],
    second_products: &[f32],
) -> Result<Box<[DiagnosticOptimizerParameterSnapshot]>, BurnDiagnosticCaptureError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(expected_parameters)
        .map_err(|_error| BurnDiagnosticCaptureError::AllocationFailed)?;
    for (index, parameter_state) in state
        .optimizer_state()
        .parameter_states()
        .iter()
        .enumerate()
    {
        let descriptor = plan.descriptor(
            u64::try_from(index).map_err(|_error| BurnDiagnosticCaptureError::StateMismatch)?,
        )?;
        if parameter_state.parameter_descriptor() != &descriptor {
            return Err(BurnDiagnosticCaptureError::StateMismatch);
        }
        let (first_moment, first_q8) =
            capture_moment(parameter_state.first_moment(), data, codebooks)?;
        let (second_moment, second_q8) =
            capture_moment(parameter_state.second_moment(), data, codebooks)?;
        if first_q8 != second_q8 {
            return Err(BurnDiagnosticCaptureError::StateMismatch);
        }
        let (first_beta_product, second_beta_product) = parameter_products(
            state.configuration().model_configuration(),
            &descriptor,
            first_products,
            second_products,
        )?;
        result.push(DiagnosticOptimizerParameterSnapshot::new(
            first_moment,
            second_moment,
            first_beta_product,
            second_beta_product,
            first_q8,
        )?);
    }
    Ok(result.into_boxed_slice())
}
