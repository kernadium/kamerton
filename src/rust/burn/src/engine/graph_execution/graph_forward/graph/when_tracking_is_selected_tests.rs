//! Host-only controls for the explicit autodiff-retention switch.

use burn::tensor::{Device, Tensor};

#[test]
fn should_preserve_values_without_retaining_autodiff_when_tracking_is_disabled() {
    // Given: a test-only host tensor with explicit autodiff tracking.
    let device = Device::flex().autodiff();
    let original = Tensor::<1>::from_floats([1.0, -2.0, 0.0], &device).require_grad();
    // When: select both retained and unretained forms through the production switch.
    let retained = super::tracking(original.clone(), true);
    let unretained = super::tracking(original, false);
    // Then: tracking changes but all stored values remain byte-identical.
    assert!(retained.is_require_grad());
    assert!(!unretained.is_require_grad());
    assert!(retained.device().is_autodiff());
    assert!(!unretained.device().is_autodiff());
    assert_eq!(retained.into_data(), unretained.into_data());
}
