//! Public rust_optimized facades consume the same genuine family APIs; these are wiring controls only.

use kamerton_optimized::{
    configuration, data_type, diagnostics, optimizer, random_number_generation, tensorpack,
};
use std::any::TypeId;

#[test]
fn should_preserve_defining_type_owners_when_shared_facades_are_consumed() {
    // Given: all six public rust_optimized facade types and their separately named shared owners.
    let owners = [
        (
            TypeId::of::<configuration::ModelConfiguration>(),
            TypeId::of::<kamerton_configuration::ModelConfiguration>(),
        ),
        (
            TypeId::of::<data_type::BFloat16>(),
            TypeId::of::<kamerton_dtypes::BFloat16>(),
        ),
        (
            TypeId::of::<diagnostics::DiagnosticInspection>(),
            TypeId::of::<kamerton_diagnostics::DiagnosticInspection>(),
        ),
        (
            TypeId::of::<optimizer::OptimizerState>(),
            TypeId::of::<kamerton_host_optimizer::OptimizerState>(),
        ),
        (
            TypeId::of::<random_number_generation::RandomInputError>(),
            TypeId::of::<kamerton_determinism::RandomInputError>(),
        ),
        (
            TypeId::of::<tensorpack::TensorRecord>(),
            TypeId::of::<kamerton_tensorpack::TensorRecord>(),
        ),
    ];
    // When: a consumer resolves the rust_optimized facade surface rather than engine-local copies.
    // Then: every identity is the original owner, including diagnostics and optimizer state.
    for (facade, defining_owner) in owners {
        assert_eq!(facade, defining_owner);
    }
}

#[test]
fn should_keep_diagnostic_capture_immutable_and_refuse_invalid_values_when_called_through_rust_optimized()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: caller-owned diagnostic values exposed through the real backend-free family facade.
    let mut values = [1.0, -2.0];
    let captured = diagnostics::DiagnosticNumericSeries::new(&values)?;
    // When: the caller changes its source and submits nonfinite or empty captures.
    values.fill(7.0);
    let nonfinite = diagnostics::DiagnosticNumericSeries::new(&[f64::NAN]);
    let empty = diagnostics::DiagnosticNumericSeries::new(&[]);
    // Then: immutable ownership and both original typed safety refusals remain enforced.
    assert_eq!(captured.values(), &[1.0, -2.0]);
    assert_eq!(
        nonfinite,
        Err(diagnostics::DiagnosticError::InvalidNumericSeries)
    );
    assert_eq!(
        empty,
        Err(diagnostics::DiagnosticError::InvalidNumericSeries)
    );
    Ok(())
}
