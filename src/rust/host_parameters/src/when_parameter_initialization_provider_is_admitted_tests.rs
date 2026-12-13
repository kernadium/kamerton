//! Behavior tests for the production strict-normal-math identity boundary.

use std::error::Error;

use super::ParameterInitializationError;
use super::initialization::initialize_parameters_with_admitted_math;
use crate::random_number_generation::{NormalMath, RandomInputError};
use crate::test_support::model_configuration;

struct MismatchedIdentityMath {
    operation_count: usize,
}

impl NormalMath for MismatchedIdentityMath {
    fn identity(&self) -> &str {
        "unadmitted_test_provider"
    }

    fn log32(&mut self, value: f32) -> Result<f32, RandomInputError> {
        self.operation_count += 1;
        Ok(value)
    }

    fn divide32(&mut self, numerator: f32, denominator: f32) -> Result<f32, RandomInputError> {
        self.operation_count += 1;
        Ok(numerator / denominator)
    }

    fn square_root32(&mut self, value: f32) -> Result<f32, RandomInputError> {
        self.operation_count += 1;
        Ok(value)
    }
}

#[test]
fn should_reject_before_materialization_when_provider_identity_differs()
-> Result<(), Box<dyn Error>> {
    // Given: a tiny configuration and an internal provider with a foreign identity.
    let configuration = model_configuration(1, 1, 1, 1, 1, true)?;
    let mut math = MismatchedIdentityMath { operation_count: 0 };

    // When: the production identity boundary runs before generic materialization.
    let observed = initialize_parameters_with_admitted_math(&configuration, 0, &mut math);

    // Then: identity mismatch is exact and no provider operation has executed.
    assert_eq!(
        observed.err(),
        Some(ParameterInitializationError::Random(
            RandomInputError::StrictNormalMathProviderIdentityMismatch
        ))
    );
    assert_eq!(math.operation_count, 0);
    Ok(())
}
