//! Exact binary32 and blockwise-q8 optimizer-moment postconditions.

use crate::DiagnosticError;
use kamerton_configuration::{ParameterShapeDescriptor, ParameterShapePlan};

use super::primitives::{
    BINARY32_REPRESENTATION, BLOCKWISE_Q8_BLOCK_SIZE, BLOCKWISE_Q8_REPRESENTATION, failure,
    require_binary32_payload, require_byte_payload, selected_elements,
};
use super::validation::CompletedResetValidationContext;
use super::{
    CompletedResetMomentKind, CompletedResetMomentSnapshot, CompletedResetQ8ReplayRequest,
    CompletedResetValidationRule,
};

pub(super) fn require(
    context: &CompletedResetValidationContext<'_>,
    parameter_plan: &ParameterShapePlan,
) -> Result<(), DiagnosticError> {
    for parameter_index in 0..parameter_plan.parameter_count() {
        let descriptor = parameter_plan.descriptor(parameter_index)?;
        let index = usize::try_from(parameter_index)
            .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
        let selected = selected_elements(&descriptor, context.reset_event.selected_slices())?;
        let before = &context.before.parameters()[index];
        let after = &context.after.parameters()[index];
        require_moment(
            context,
            &descriptor,
            &selected,
            before.first_moment(),
            after.first_moment(),
            CompletedResetMomentKind::First,
        )?;
        require_moment(
            context,
            &descriptor,
            &selected,
            before.second_moment(),
            after.second_moment(),
            CompletedResetMomentKind::Second,
        )?;
    }
    Ok(())
}

fn require_moment(
    context: &CompletedResetValidationContext<'_>,
    descriptor: &ParameterShapeDescriptor,
    selected: &[bool],
    before: &CompletedResetMomentSnapshot,
    after: &CompletedResetMomentSnapshot,
    kind: CompletedResetMomentKind,
) -> Result<(), DiagnosticError> {
    if before.representation_id() == BINARY32_REPRESENTATION {
        return require_binary32_moment(selected, before, after);
    }
    require_q8_moment(context, descriptor, selected, before, after, kind)
}

fn require_binary32_moment(
    selected: &[bool],
    before: &CompletedResetMomentSnapshot,
    after: &CompletedResetMomentSnapshot,
) -> Result<(), DiagnosticError> {
    let before_bits = before
        .binary32()
        .ok_or_else(|| failure(CompletedResetValidationRule::SnapshotRepresentation))?
        .bits();
    let after_bits = after
        .binary32()
        .ok_or_else(|| failure(CompletedResetValidationRule::SnapshotRepresentation))?
        .bits();
    let invalid = selected.iter().zip(before_bits).zip(after_bits).any(
        |((is_selected, before_value), after_value)| {
            let expected = if *is_selected { 0 } else { *before_value };
            *after_value != expected
        },
    );
    if invalid {
        return Err(failure(CompletedResetValidationRule::Binary32MomentImage));
    }
    Ok(())
}

fn require_q8_moment(
    context: &CompletedResetValidationContext<'_>,
    descriptor: &ParameterShapeDescriptor,
    selected: &[bool],
    before: &CompletedResetMomentSnapshot,
    after: &CompletedResetMomentSnapshot,
    kind: CompletedResetMomentKind,
) -> Result<(), DiagnosticError> {
    let request = CompletedResetQ8ReplayRequest {
        parameter: descriptor,
        moment_kind: kind,
        before,
        selected_elements: selected,
    };
    let replayed = context
        .q8_replay
        .replay(request)?
        .ok_or_else(|| failure(CompletedResetValidationRule::Q8MomentReplay))?;
    require_replayed_q8(&replayed, descriptor)?;
    let codes = replayed
        .codes()
        .zip(after.codes())
        .is_some_and(|(left, right)| left.bytes() == right.bytes());
    let scales = replayed
        .scales()
        .zip(after.scales())
        .is_some_and(|(left, right)| left.bits() == right.bits());
    if !codes || !scales {
        return Err(failure(CompletedResetValidationRule::Q8MomentImage));
    }
    Ok(())
}

fn require_replayed_q8(
    replayed: &CompletedResetMomentSnapshot,
    descriptor: &ParameterShapeDescriptor,
) -> Result<(), DiagnosticError> {
    if replayed.representation_id() != BLOCKWISE_Q8_REPRESENTATION
        || replayed.binary32().is_some()
        || replayed.codes().is_none()
        || replayed.scales().is_none()
    {
        return Err(failure(CompletedResetValidationRule::Q8MomentReplay));
    }
    let element_count = usize::try_from(descriptor.shape().element_count())
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
    let scale_count = descriptor
        .shape()
        .element_count()
        .div_ceil(BLOCKWISE_Q8_BLOCK_SIZE);
    require_byte_payload(
        replayed
            .codes()
            .ok_or_else(|| failure(CompletedResetValidationRule::Q8MomentReplay))?,
        element_count,
        CompletedResetValidationRule::Q8MomentReplay,
    )?;
    require_binary32_payload(
        replayed
            .scales()
            .ok_or_else(|| failure(CompletedResetValidationRule::Q8MomentReplay))?,
        usize::try_from(scale_count)
            .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?,
        CompletedResetValidationRule::Q8MomentReplay,
    )
}
