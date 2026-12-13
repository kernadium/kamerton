//! rust_cubecl optimizer snapshot capture over the existing explicit resident readback port.

use super::optimizer_values::{capture_first_codebook, decode_q8, parameter_products, series};
use kamerton_configuration::ParameterShapePlan;
use kamerton_diagnostics::{
    CapturedDiagnosticOptimizerSnapshot, DiagnosticNumericSeries, DiagnosticOptimizerIdentity,
    DiagnosticOptimizerParameterSnapshot,
};

use super::CubeClDiagnosticCaptureError;
use crate::backend_adapter::{CubeClOptimizerAllocation, CubeClOptimizerAllocationPort};
use crate::optimizer::{
    CohortLayout, OptimizerMomentState, OptimizerStateDumpPort, OptimizerStateTensor,
};
use crate::runner::{CubeClOptimizerState, CubeClTrainingState};

pub(super) fn capture(
    state: &CubeClTrainingState,
) -> Result<CapturedDiagnosticOptimizerSnapshot, CubeClDiagnosticCaptureError> {
    let optimizer_configuration = state
        .configuration()
        .optimizer_configuration()
        .ok_or(CubeClDiagnosticCaptureError::ConfigurationMismatch)?;
    let resident = state.optimizer_state();
    if resident.optimizer_variant() != optimizer_configuration.optimizer_variant()
        || resident.parameter_generation_id() != state.engine().parameter_generation_id().as_str()
    {
        return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
    }
    let port = CubeClOptimizerAllocationPort::new(state.engine());
    port.synchronize_checkpoint()?;
    let model = state.configuration().model_configuration();
    let plan = ParameterShapePlan::new(model);
    let cohort_layout = CohortLayout::derive_from_model(model)?;
    let (first_products, second_products) = capture_products(&port, resident)?;
    if u64::try_from(first_products.len()).ok() != Some(resident.cohort_ages().cohort_count())
        || second_products.len() != first_products.len()
    {
        return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
    }
    let parameter_states = capture_parameter_states(
        &port,
        resident,
        &plan,
        cohort_layout,
        &first_products,
        &second_products,
    )?;
    let any_q8 = parameter_states
        .iter()
        .any(DiagnosticOptimizerParameterSnapshot::uses_blockwise_q8);
    let first_moment_codebook = any_q8.then(capture_first_codebook).transpose()?;
    CapturedDiagnosticOptimizerSnapshot::new(
        DiagnosticOptimizerIdentity {
            role: "kamerton.cubecl-diagnostic-optimizer-snapshot/v1",
            configuration_sha256: state.configuration().configuration_sha256(),
            parameter_generation_id: resident.parameter_generation_id(),
            optimizer_variant_id: resident.optimizer_variant().identifier(),
        },
        None,
        first_moment_codebook,
        parameter_states.into_boxed_slice(),
    )
    .map_err(|_error| CubeClDiagnosticCaptureError::AllocationFailed)
}

fn capture_products(
    port: &CubeClOptimizerAllocationPort<'_>,
    state: &CubeClOptimizerState,
) -> Result<(Vec<f32>, Vec<f32>), CubeClDiagnosticCaptureError> {
    let ages = state.cohort_ages();
    Ok((
        read_binary32(port, ages.first_beta_product())?,
        read_binary32(port, ages.second_beta_product())?,
    ))
}

fn capture_parameter_states(
    port: &CubeClOptimizerAllocationPort<'_>,
    state: &CubeClOptimizerState,
    plan: &ParameterShapePlan,
    cohort_layout: CohortLayout,
    first_products: &[f32],
    second_products: &[f32],
) -> Result<Vec<DiagnosticOptimizerParameterSnapshot>, CubeClDiagnosticCaptureError> {
    let expected = usize::try_from(plan.parameter_count())
        .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?;
    if state.parameter_states().len() != expected {
        return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
    }
    let mut snapshots = Vec::new();
    snapshots
        .try_reserve_exact(expected)
        .map_err(|_| CubeClDiagnosticCaptureError::AllocationFailed)?;
    for (index, parameter_state) in state.parameter_states().iter().enumerate() {
        let descriptor = plan.descriptor(
            u64::try_from(index)
                .map_err(|_| CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch)?,
        )?;
        if parameter_state.parameter_descriptor() != &descriptor {
            return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
        }
        let (first_moment, first_q8) = capture_moment(port, parameter_state.first_moment())?;
        let (second_moment, second_q8) = capture_moment(port, parameter_state.second_moment())?;
        if first_q8 != second_q8 {
            return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
        }
        let (first_beta_product, second_beta_product) =
            parameter_products(cohort_layout, &descriptor, first_products, second_products)?;
        snapshots.push(DiagnosticOptimizerParameterSnapshot::new(
            first_moment,
            second_moment,
            first_beta_product,
            second_beta_product,
            first_q8,
        )?);
    }
    Ok(snapshots)
}

fn capture_moment(
    port: &CubeClOptimizerAllocationPort<'_>,
    moment: &OptimizerMomentState<CubeClOptimizerAllocation>,
) -> Result<(DiagnosticNumericSeries, bool), CubeClDiagnosticCaptureError> {
    match moment {
        OptimizerMomentState::Binary32(tensor) => {
            Ok((series(&read_binary32(port, tensor)?)?, false))
        }
        OptimizerMomentState::BlockwiseQ8(q8) => {
            let codes =
                port.readback(q8.moment_code().descriptor(), q8.moment_code().allocation())?;
            let scales = read_binary32(port, q8.moment_scale())?;
            let values = decode_q8(q8.moment_kind(), &codes, &scales)?;
            Ok((series(&values)?, true))
        }
    }
}

fn read_binary32(
    port: &CubeClOptimizerAllocationPort<'_>,
    tensor: &OptimizerStateTensor<CubeClOptimizerAllocation>,
) -> Result<Vec<f32>, CubeClDiagnosticCaptureError> {
    let bytes = port.readback(tensor.descriptor(), tensor.allocation())?;
    let (words, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(CubeClDiagnosticCaptureError::RuntimeEvidenceMismatch);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(words.len())
        .map_err(|_| CubeClDiagnosticCaptureError::AllocationFailed)?;
    values.extend(
        words
            .iter()
            .map(|word| f32::from_bits(u32::from_le_bytes(*word))),
    );
    Ok(values)
}
