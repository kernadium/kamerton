//! Exact event, advisory-plan, generation, ledger, and cohort bindings.

use std::collections::BTreeMap;

use crate::DiagnosticError;

use super::primitives::{
    MAXIMUM_RESET_GENERATION, failure, intermediate_cohort_ordinal, is_lower_sha256,
};
use super::validation::CompletedResetValidationContext;
use super::{CompletedResetEventSliceSnapshot, CompletedResetValidationRule};

pub(super) fn require_bindings(
    context: &CompletedResetValidationContext<'_>,
) -> Result<(), DiagnosticError> {
    if context.reset_event.fields().pre_parameter_generation_id
        == context.reset_event.fields().post_parameter_generation_id
    {
        return Err(failure(
            CompletedResetValidationRule::EventGenerationBinding,
        ));
    }
    require_plan_bindings(context)?;
    require_generation_bindings(context)?;
    require_selections(context)?;
    require_ledger_advance(context)?;
    require_cohort_bindings(context)
}

fn require_plan_bindings(
    context: &CompletedResetValidationContext<'_>,
) -> Result<(), DiagnosticError> {
    let event = context.reset_event;
    let fields = event.fields();
    if !is_lower_sha256(context.expected_action_identity_sha256)
        || fields.action_identity_sha256 != context.expected_action_identity_sha256
    {
        return Err(failure(CompletedResetValidationRule::EventActionIdentity));
    }
    let optimizer = context
        .configuration
        .optimizer_configuration()
        .ok_or_else(|| failure(CompletedResetValidationRule::InputAuthentication))?;
    let expected_seed = format!("0x{:016x}", context.initialization_record.parameter_seed());
    if !plan_bindings_match(context, &expected_seed)
        || !optimizer_bindings_match(context, optimizer.optimizer_variant().identifier())
    {
        return Err(failure(CompletedResetValidationRule::EventPlanBinding));
    }
    Ok(())
}

fn plan_bindings_match(context: &CompletedResetValidationContext<'_>, expected_seed: &str) -> bool {
    let fields = context.reset_event.fields();
    context.reset_event.selected_slices().len() == context.reset_plan.selections().len()
        && fields.policy_identity_sha256.as_deref()
            == Some(context.reset_plan.policy_identity_sha256())
        && fields.parameter_seed == expected_seed
        && context.reset_plan.configuration_sha256() == context.configuration.configuration_sha256()
}

fn optimizer_bindings_match(
    context: &CompletedResetValidationContext<'_>,
    expected_variant: &str,
) -> bool {
    let actual = &context.reset_event.fields().optimizer_variant_id;
    actual == expected_variant
        && actual == &context.before.fields().optimizer_variant_id
        && actual == &context.after.fields().optimizer_variant_id
}

fn require_generation_bindings(
    context: &CompletedResetValidationContext<'_>,
) -> Result<(), DiagnosticError> {
    let fields = context.reset_event.fields();
    let valid = fields.pre_parameter_generation_id
        == context.before.fields().parameter_generation_id
        && fields.post_parameter_generation_id == context.after.fields().parameter_generation_id
        && fields.pre_ledger_sha256 == context.before.ledger().canonical_payload().sha256()
        && fields.post_ledger_sha256 == context.after.ledger().canonical_payload().sha256()
        && fields.initialization_identity_sha256
            == context.before.ledger().initialization_identity_sha256()
        && fields.initialization_identity_sha256
            == context.after.ledger().initialization_identity_sha256();
    if !valid {
        return Err(failure(
            CompletedResetValidationRule::EventGenerationBinding,
        ));
    }
    Ok(())
}

fn require_selections(
    context: &CompletedResetValidationContext<'_>,
) -> Result<(), DiagnosticError> {
    let slices = context.reset_event.selected_slices();
    if slices.is_empty() || slices.len() != context.reset_plan.selections().len() {
        return Err(failure(CompletedResetValidationRule::EventSliceInventory));
    }
    for (coordinate, slice) in context.reset_plan.selections().iter().zip(slices) {
        let configuration = context.configuration.model_configuration();
        let in_domain = slice.block_number() < configuration.block_count() as u64
            && slice.intermediate_index() < configuration.intermediate_width() as u64
            && (1..=MAXIMUM_RESET_GENERATION).contains(&slice.reset_generation());
        if slice.block_number() != coordinate.block_number()
            || slice.intermediate_index() != coordinate.intermediate_index()
            || !in_domain
        {
            return Err(failure(CompletedResetValidationRule::EventSliceInventory));
        }
        require_slice_digests(slice)?;
    }
    Ok(())
}

fn require_slice_digests(slice: &CompletedResetEventSliceSnapshot) -> Result<(), DiagnosticError> {
    let valid = is_lower_sha256(slice.up_projection_row_sha256())
        && is_lower_sha256(slice.gate_projection_row_sha256())
        && is_lower_sha256(slice.down_projection_column_sha256());
    if !valid {
        return Err(failure(CompletedResetValidationRule::EventSliceDigest));
    }
    Ok(())
}

fn require_ledger_advance(
    context: &CompletedResetValidationContext<'_>,
) -> Result<(), DiagnosticError> {
    let mut expected = BTreeMap::new();
    for entry in context.before.ledger().entries() {
        expected.insert(
            (entry.block_number(), entry.intermediate_index()),
            entry.reset_generation(),
        );
    }
    for slice in context.reset_event.selected_slices() {
        let coordinate = (slice.block_number(), slice.intermediate_index());
        let prior = expected.get(&coordinate).copied().unwrap_or(0);
        if prior == MAXIMUM_RESET_GENERATION {
            return Err(failure(CompletedResetValidationRule::LedgerAdvance));
        }
        expected.insert(coordinate, prior + 1);
    }
    if expected.len() != context.after.ledger().entries().len() {
        return Err(failure(CompletedResetValidationRule::LedgerAdvance));
    }
    for ((coordinate, generation), actual) in expected.iter().zip(context.after.ledger().entries())
    {
        if *coordinate != (actual.block_number(), actual.intermediate_index())
            || *generation != actual.reset_generation()
        {
            return Err(failure(CompletedResetValidationRule::LedgerAdvance));
        }
    }
    Ok(())
}

fn require_cohort_bindings(
    context: &CompletedResetValidationContext<'_>,
) -> Result<(), DiagnosticError> {
    let configuration = context.configuration.model_configuration();
    for slice in context.reset_event.selected_slices() {
        let expected = intermediate_cohort_ordinal(
            configuration,
            slice.block_number(),
            slice.intermediate_index(),
        );
        let generation = context.after.ledger().entries().binary_search_by_key(
            &(slice.block_number(), slice.intermediate_index()),
            |entry| (entry.block_number(), entry.intermediate_index()),
        );
        let bound = generation
            .ok()
            .and_then(|index| context.after.ledger().entries().get(index))
            .is_some_and(|entry| entry.reset_generation() == slice.reset_generation());
        if slice.update_cohort_ordinal() != expected || !bound {
            return Err(failure(CompletedResetValidationRule::EventCohortBinding));
        }
    }
    Ok(())
}
