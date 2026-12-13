//! Optimizer-owned immutable logical observation of validated live state; no artifact roundtrip.

use crate::configuration::InitializationRecord;

use super::cohort_layout::CohortLayout;
use super::q8_codebook::authenticated_codebook;
use super::{
    OptimizerMomentKind, OptimizerMomentStorage, OptimizerMomentStorageKind,
    OptimizerStateAndLedger, OptimizerStateBindings, OptimizerStateCodecError, OptimizerStateError,
    decode_q8_moment_block, require_live_state,
};

/// Immutable logical moment and cohort observation for one parameter.
pub struct NativeOptimizerParameterSnapshot {
    /// Logical first observation.
    pub first: Box<[f64]>,
    /// Logical second observation.
    pub second: Box<[f64]>,
    /// Logical first product observation.
    pub first_product: Box<[f64]>,
    /// Logical second product observation.
    pub second_product: Box<[f64]>,
    /// Logical blockwise observation.
    pub blockwise: bool,
}

/// Immutable observation of authenticated live optimizer state.
pub struct NativeOptimizerDiagnosticSnapshot {
    /// Logical parameters observation.
    pub parameters: Box<[NativeOptimizerParameterSnapshot]>,
    /// Logical codebook observation.
    pub codebook: Box<[f64]>,
}

/// Observes authenticated live state without a persistence roundtrip.
///
/// # Errors
///
/// Returns a typed authority, state-domain, or allocation refusal.
pub fn capture_native_diagnostics(
    bindings: &OptimizerStateBindings<'_>,
    state: &OptimizerStateAndLedger,
    initialization: &InitializationRecord,
) -> Result<NativeOptimizerDiagnosticSnapshot, OptimizerStateCodecError> {
    require_live_state(bindings, state, initialization)?;
    let layout = CohortLayout::derive(bindings.parameter_plan())?;
    let mut parameters = Vec::new();
    parameters
        .try_reserve_exact(state.optimizer_state().parameter_states().len())
        .map_err(|_| OptimizerStateCodecError::AllocationFailed)?;
    for (index, parameter) in state
        .optimizer_state()
        .parameter_states()
        .iter()
        .enumerate()
    {
        let descriptor = bindings.parameter_plan().descriptor(index as u64)?;
        let mut first_product = Vec::new();
        let mut second_product = Vec::new();
        let ages = state.optimizer_state().cohort_ages();
        for element in 0..descriptor.shape().element_count() {
            let cohort = usize::try_from(
                layout
                    .cohort_ordinal(&descriptor, element)
                    .map_err(OptimizerStateError::from)?,
            )
            .map_err(|_| OptimizerStateCodecError::ResourceBudgetOverflow)?;
            first_product.push(f64::from(ages.first_beta_product()[cohort]));
            second_product.push(f64::from(ages.second_beta_product()[cohort]));
        }
        parameters.push(NativeOptimizerParameterSnapshot {
            first: logical_moment(parameter.first_moment(), OptimizerMomentKind::First)?,
            second: logical_moment(parameter.second_moment(), OptimizerMomentKind::Second)?,
            first_product: first_product.into_boxed_slice(),
            second_product: second_product.into_boxed_slice(),
            blockwise: parameter.first_moment().storage_kind()
                == OptimizerMomentStorageKind::BlockwiseQ8,
        });
    }
    Ok(NativeOptimizerDiagnosticSnapshot {
        parameters: parameters.into_boxed_slice(),
        codebook: authenticated_codebook(OptimizerMomentKind::First)?
            .iter()
            .copied()
            .map(f64::from)
            .collect(),
    })
}

fn logical_moment(
    moment: &OptimizerMomentStorage,
    kind: OptimizerMomentKind,
) -> Result<Box<[f64]>, OptimizerStateCodecError> {
    if let Some(values) = moment.binary32_values() {
        return Ok(values.iter().copied().map(f64::from).collect());
    }
    let codes = moment
        .blockwise_q8_codes()
        .ok_or(OptimizerStateCodecError::StateRepresentationMismatch)?;
    let scales = moment
        .blockwise_q8_scales()
        .ok_or(OptimizerStateCodecError::StateRepresentationMismatch)?;
    let mut logical = vec![0.0_f32; codes.len()];
    for ((codes, destination), scale) in codes.chunks(256).zip(logical.chunks_mut(256)).zip(scales)
    {
        decode_q8_moment_block(kind, codes, *scale, destination)?;
    }
    Ok(logical.into_iter().map(f64::from).collect())
}
