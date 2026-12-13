//! Custody controls for the test-only observer, not a second arithmetic implementation.

use super::capture;
use crate::adamw_update::{AdamWElementInput, apply_adamw};
use crate::step_test_support::StepFixture;
use std::error::Error;

fn update() -> Result<(), Box<dyn Error>> {
    let fixture = StepFixture::adamw32(0.5)?;
    apply_adamw(
        &fixture.configuration,
        &fixture.plan.descriptor(0)?,
        AdamWElementInput {
            master_parameter: 1.0,
            gradient: 0.5,
            first_moment: 0.0,
            second_moment: 0.0,
            first_beta_product: fixture.configuration.beta_one(),
            second_beta_product: fixture.configuration.beta_two(),
        },
    )?;
    Ok(())
}

#[test]
fn should_retain_only_actual_operations_within_the_capture_scope() -> Result<(), Box<dyn Error>> {
    // Given: the real first-step law executes once outside an observer.
    update()?;
    let (_, absent) = capture(|| ())?;
    assert!(absent.is_empty());
    // When: the same actual update executes in one test-owned capture.
    let (result, observations) = capture(update)?;
    result?;
    // Then: precisely one element's existing four operations and operands are retained.
    assert_eq!(observations.len(), 1);
    let [first, second, root, direction] = observations[0].operation_bits;
    assert_eq!(root[0], second[2]);
    assert_eq!(root[1], 0);
    assert_eq!(direction[0], first[2]);
    assert!(!observations[0].parameter_name.is_empty());
    Ok(())
}

#[test]
fn should_refuse_nested_capture_without_losing_outer_observations() -> Result<(), Box<dyn Error>> {
    // Given: an active observer owns the real update's custody.
    let (result, observations) = capture(|| {
        update()?;
        // When: another observer tries to take the same thread.
        assert_eq!(
            capture(|| ()).err(),
            Some("optimizer elementary observation is already active")
        );
        Ok::<_, Box<dyn Error>>(())
    })?;
    result?;
    // Then: the refusal leaves the original actual operation intact.
    assert_eq!(observations.len(), 1);
    Ok(())
}

#[test]
fn should_clear_the_observer_when_the_captured_work_unwinds() -> Result<(), Box<dyn Error>> {
    // Given: an observer's work unwinds before returning its retained observations.
    let failed = std::panic::catch_unwind(|| {
        capture(|| -> Result<(), Box<dyn Error>> {
            update()?;
            std::panic::resume_unwind(Box::new("planted observation unwind"))
        })
    });
    // When: ordinary work creates a fresh observer on that same thread.
    let (result, observations) = capture(update)?;
    result?;
    // Then: no stale scope or observation survives the failed capture.
    assert!(failed.is_err());
    assert_eq!(observations.len(), 1);
    Ok(())
}
