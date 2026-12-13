//! Admission control and physical parity witnesses for no-cache forward.

use std::error::Error;

use crate::engine::when_graph_forward_is_exercised_tests::{configuration, shape};
use crate::engine::{forward, initialize, initialize_rocm_unregistered};

#[test]
fn should_refuse_host_owner_when_unretained_forward_is_requested() -> Result<(), Box<dyn Error>> {
    // Given: the explicit test-only host parameter owner, not a shipped CPU graph route.
    let mut engine = initialize(
        &configuration(true)?,
        &crate::test_support::initialization_input(0)?,
    )?;
    // When: request production no-cache graph forward using the non-ROCm owner.
    let result = super::forward_without_retention(
        &mut engine,
        &shape([2, 2])?,
        &[1.0, 2.0, 3.0, 4.0],
        "batch",
        None,
    );
    // Then: the owner mismatch refuses without creating cache authority.
    assert!(result.is_err());
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_preserve_prediction_and_clear_authority_when_physical_forward_omits_cache()
-> Result<(), Box<dyn Error>> {
    // Given: a physical ROCm owner and its successful retained forward/cache authority.
    let mut engine = initialize_rocm_unregistered(
        &configuration(true)?,
        &crate::test_support::initialization_input(0)?,
        0,
    )?;
    let input_shape = shape([2, 2])?;
    let values = [1.0, 2.0, 3.0, 4.0];
    let retained = forward(&mut engine, &input_shape, &values, "batch")?;
    assert!(engine.activation_cache().is_some());
    let refused =
        super::forward_without_retention(&mut engine, &shape([2, 1])?, &values, "batch", None);
    assert!(refused.is_err());
    assert!(engine.activation_cache().is_some());
    // When: execute the same graph without retaining backward authority.
    let (unretained, loss) =
        super::forward_without_retention(&mut engine, &input_shape, &values, "batch", None)?;
    // Then: predictions match while loss and retained cache authority are absent.
    assert_eq!(retained.output_values(), unretained.output_values());
    assert!(loss.is_none());
    assert!(engine.activation_cache().is_none());
    Ok(())
}
