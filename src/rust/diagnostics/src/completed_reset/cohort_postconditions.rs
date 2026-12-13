//! Exact OPT-AGE-001 dense cohort-product postconditions.

use crate::DiagnosticError;

use super::CompletedResetValidationRule;
use super::primitives::failure;
use super::validation::CompletedResetValidationContext;

pub(super) fn require(
    context: &CompletedResetValidationContext<'_>,
) -> Result<(), DiagnosticError> {
    let before_first = context.before.cohorts().first_beta_product().bits();
    let before_second = context.before.cohorts().second_beta_product().bits();
    let after_first = context.after.cohorts().first_beta_product().bits();
    let after_second = context.after.cohorts().second_beta_product().bits();
    let inventory_matches = before_first.len() == after_first.len()
        && before_second.len() == after_second.len()
        && context.before.cohorts().update_count() == context.after.cohorts().update_count();
    if !inventory_matches {
        return Err(failure(CompletedResetValidationRule::CohortInventory));
    }
    let selected: Vec<u64> = context
        .reset_event
        .selected_slices()
        .iter()
        .map(super::CompletedResetEventSliceSnapshot::update_cohort_ordinal)
        .collect();
    for (
        index,
        ((before_first_value, after_first_value), (before_second_value, after_second_value)),
    ) in before_first
        .iter()
        .zip(after_first)
        .zip(before_second.iter().zip(after_second))
        .enumerate()
    {
        let ordinal = u64::try_from(index)
            .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
        let is_selected = selected.binary_search(&ordinal).is_ok();
        let expected_first = if is_selected {
            1.0_f32.to_bits()
        } else {
            *before_first_value
        };
        let expected_second = if is_selected {
            1.0_f32.to_bits()
        } else {
            *before_second_value
        };
        if *after_first_value != expected_first || *after_second_value != expected_second {
            return Err(failure(CompletedResetValidationRule::CohortValues));
        }
    }
    Ok(())
}
