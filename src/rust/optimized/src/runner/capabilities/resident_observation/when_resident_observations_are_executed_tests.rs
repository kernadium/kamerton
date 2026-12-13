//! Independent reads of actual kernel witnesses reject a static implemented advertisement.

use super::*;
use std::{error::Error, sync::atomic::Ordering};

#[test]
fn should_execute_all_library_cycles_when_resident_support_is_observed()
-> Result<(), Box<dyn Error>> {
    // Given: untouched production owners, retaining only independent actual-kernel counters.
    PROJECTION_WITNESSES.with(|witnesses| witnesses.borrow_mut().clear());
    // When: the production capability entry point, without an injected factory, executes.
    let observed = observe()?;
    let witnesses =
        PROJECTION_WITNESSES.with(|witnesses| std::mem::take(&mut *witnesses.borrow_mut()));
    // Then: replacing the driver with static implemented rows leaves zero real completions and fails.
    assert_eq!(
        witnesses.len(),
        observed
            .rows()
            .iter()
            .filter(|row| { row.status() == TrainingStateResidencyStatus::Implemented })
            .count()
    );
    assert!(!witnesses.is_empty());
    for witness in witnesses {
        assert_eq!(witness.load(Ordering::Relaxed), 4 * 5);
    }
    Ok(())
}
