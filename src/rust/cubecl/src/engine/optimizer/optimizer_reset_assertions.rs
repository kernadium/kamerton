//! Independent host-side assertions for resident optimizer-reset candidates.

use std::error::Error;

use kamerton_configuration::ParameterShapeDescriptor;
use kamerton_dtypes::{BlockwiseQ8MomentKind, validate_blockwise_q8_block};

use super::InitializedCubeClEngine;
use super::optimizer_reset_test_support::material_value;
use super::optimizer_step_readback::read_f32;
use crate::optimizer::{OptimizerMomentState, OptimizerResetEventSlice, OptimizerStateTensor};
use crate::{CubeClOptimizerAllocation, CubeClOptimizerResetCandidate, CubeClOptimizerState};

pub(super) fn assert_reset_transition(
    engine: &InitializedCubeClEngine,
    current_state: &CubeClOptimizerState,
    candidate: &CubeClOptimizerResetCandidate,
) -> Result<(), Box<dyn Error>> {
    let selections = candidate.publication().event().selected_slices();
    assert_parameters(engine, candidate, selections)?;
    assert_moments(
        engine,
        current_state,
        candidate.optimizer_state(),
        selections,
    )?;
    assert_ages(
        engine,
        current_state,
        candidate.optimizer_state(),
        selections,
    )
}

fn assert_parameters(
    engine: &InitializedCubeClEngine,
    candidate: &CubeClOptimizerResetCandidate,
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    for (current, next) in engine
        .parameter_registry()
        .entries()
        .iter()
        .zip(candidate.parameter_registry().entries())
    {
        let current_values = read_f32(engine, current.tensor())?;
        let next_values = read_f32(engine, next.tensor())?;
        for (element, (before, after)) in current_values.iter().zip(&next_values).enumerate() {
            let replacement =
                expected_replacement(next.descriptor(), u64::try_from(element)?, selections)?;
            match replacement {
                Some(value) => assert_eq!(after.to_bits(), value.to_bits()),
                None => assert_eq!(after.to_bits(), before.to_bits()),
            }
        }
    }
    Ok(())
}

fn assert_moments(
    engine: &InitializedCubeClEngine,
    current: &CubeClOptimizerState,
    next: &CubeClOptimizerState,
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    for (before, after) in current
        .parameter_states()
        .iter()
        .zip(next.parameter_states())
    {
        let descriptor = after.parameter_descriptor();
        assert_moment(
            engine,
            descriptor,
            before.first_moment(),
            after.first_moment(),
            BlockwiseQ8MomentKind::First,
            selections,
        )?;
        assert_moment(
            engine,
            descriptor,
            before.second_moment(),
            after.second_moment(),
            BlockwiseQ8MomentKind::Second,
            selections,
        )?;
    }
    Ok(())
}

fn assert_moment(
    engine: &InitializedCubeClEngine,
    descriptor: &ParameterShapeDescriptor,
    before: &OptimizerMomentState<CubeClOptimizerAllocation>,
    after: &OptimizerMomentState<CubeClOptimizerAllocation>,
    kind: BlockwiseQ8MomentKind,
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    if let (Some(before), Some(after)) = (before.binary32(), after.binary32()) {
        return assert_binary_moment(engine, descriptor, before, after, selections);
    }
    let before = before.blockwise_q8().ok_or("missing current q8 moment")?;
    let after = after.blockwise_q8().ok_or("missing candidate q8 moment")?;
    let before_codes = read_u8(engine, before.moment_code())?;
    let before_scales = read_f32_state(engine, before.moment_scale())?;
    let after_codes = read_u8(engine, after.moment_code())?;
    let after_scales = read_f32_state(engine, after.moment_scale())?;
    assert_eq!(before_codes.len(), after_codes.len());
    assert_eq!(before_scales.len(), after_scales.len());
    // Complete changed-block bytes are independently bound by the retained state-dump KAT
    // in the calling test. Here check representation, selected zeros, and untouched storage.
    for (block, codes) in after_codes.chunks(256).enumerate() {
        validate_blockwise_q8_block(kind, codes, after_scales[block])?;
        let start = block * 256;
        let mut changed = false;
        for (offset, code) in codes.iter().enumerate() {
            if expected_replacement(descriptor, u64::try_from(start + offset)?, selections)?
                .is_some()
            {
                assert_eq!(*code, kind.zero_code());
                changed = true;
            }
        }
        if !changed {
            assert_eq!(codes, &before_codes[start..start + codes.len()]);
            assert_eq!(
                after_scales[block].to_bits(),
                before_scales[block].to_bits()
            );
        }
    }
    Ok(())
}

fn assert_binary_moment(
    engine: &InitializedCubeClEngine,
    descriptor: &ParameterShapeDescriptor,
    before: &OptimizerStateTensor<CubeClOptimizerAllocation>,
    after: &OptimizerStateTensor<CubeClOptimizerAllocation>,
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    let before_values = read_f32_state(engine, before)?;
    let after_values = read_f32_state(engine, after)?;
    for (element, (old, new)) in before_values.iter().zip(&after_values).enumerate() {
        let selected =
            expected_replacement(descriptor, u64::try_from(element)?, selections)?.is_some();
        assert_eq!(new.to_bits(), if selected { 0 } else { old.to_bits() });
    }
    Ok(())
}

fn assert_ages(
    engine: &InitializedCubeClEngine,
    current: &CubeClOptimizerState,
    next: &CubeClOptimizerState,
    selections: &[OptimizerResetEventSlice],
) -> Result<(), Box<dyn Error>> {
    for (before, after) in [
        (
            current.cohort_ages().first_beta_product(),
            next.cohort_ages().first_beta_product(),
        ),
        (
            current.cohort_ages().second_beta_product(),
            next.cohort_ages().second_beta_product(),
        ),
    ] {
        let before_values = read_f32_state(engine, before)?;
        let after_values = read_f32_state(engine, after)?;
        for (ordinal, (old, new)) in before_values.iter().zip(&after_values).enumerate() {
            let selected = selections.iter().any(|slice| {
                usize::try_from(slice.selection().update_cohort_ordinal()) == Ok(ordinal)
            });
            assert_eq!(
                new.to_bits(),
                if selected {
                    1.0_f32.to_bits()
                } else {
                    old.to_bits()
                }
            );
        }
    }
    let before_count = read_bytes(engine, current.cohort_ages().update_count())?;
    let after_count = read_bytes(engine, next.cohort_ages().update_count())?;
    assert_eq!(after_count, before_count);
    Ok(())
}

fn expected_replacement(
    descriptor: &ParameterShapeDescriptor,
    element: u64,
    selections: &[OptimizerResetEventSlice],
) -> Result<Option<f32>, Box<dyn Error>> {
    kamerton_host_optimizer::reset::resident_test_support::expected_reset_element_value(
        descriptor,
        element,
        selections,
        material_value,
    )
}

fn read_f32_state(
    engine: &InitializedCubeClEngine,
    tensor: &OptimizerStateTensor<CubeClOptimizerAllocation>,
) -> Result<Vec<f32>, Box<dyn Error>> {
    read_f32(engine, tensor.allocation().tensor())
}

fn read_u8(
    engine: &InitializedCubeClEngine,
    tensor: &OptimizerStateTensor<CubeClOptimizerAllocation>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    read_bytes(engine, tensor)
}

fn read_bytes(
    engine: &InitializedCubeClEngine,
    tensor: &OptimizerStateTensor<CubeClOptimizerAllocation>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    Ok(engine
        .client()
        .read_one(tensor.allocation().tensor().handle.clone())?
        .to_vec())
}
