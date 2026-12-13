//! Input/domain and optimizer-output controls for the scalar AdamW law.

use rstest::rstest;
use std::error::Error;

use super::super::step_test_support::StepFixture;
use super::{AdamWElementInput, OptimizerStepError, apply_adamw};

enum ElementFault {
    NonfiniteMaster,
    SecondMomentOverflow,
    NegativeSecondMoment,
    NegativeZeroProduct,
    UnadvancedProduct,
    ParameterOverflow,
}

#[rstest]
#[case::nonfinite_master(
    ElementFault::NonfiniteMaster,
    OptimizerStepError::NonFinite("master parameter")
)]
#[case::second_moment_output(
    ElementFault::SecondMomentOverflow,
    OptimizerStepError::NonFinite("corrected second moment")
)]
#[case::negative_second(
    ElementFault::NegativeSecondMoment,
    OptimizerStepError::InvalidNumericDomain("second moment")
)]
#[case::negative_zero_product(
    ElementFault::NegativeZeroProduct,
    OptimizerStepError::InvalidNumericDomain("first-beta product")
)]
#[case::unadvanced_product(
    ElementFault::UnadvancedProduct,
    OptimizerStepError::InvalidNumericDomain("first-beta product")
)]
#[case::parameter_output(
    ElementFault::ParameterOverflow,
    OptimizerStepError::NonFinite("master parameter")
)]
fn should_refuse_invalid_inputs_and_nonfinite_optimizer_outputs(
    #[case] fault: ElementFault,
    #[case] expected: OptimizerStepError,
) -> Result<(), Box<dyn Error>> {
    // Given: the independent first-step KAT's inputs and one exact fault.
    let fixture = StepFixture::adamw32(0.5)?;
    let mut input = AdamWElementInput {
        master_parameter: 1.0,
        gradient: 0.5,
        first_moment: 0.0,
        second_moment: 0.0,
        first_beta_product: fixture.configuration.beta_one(),
        second_beta_product: fixture.configuration.beta_two(),
    };
    match fault {
        ElementFault::NonfiniteMaster => input.master_parameter = f32::NAN,
        ElementFault::SecondMomentOverflow => input.gradient = f32::MAX,
        ElementFault::NegativeSecondMoment => input.second_moment = -1.0,
        ElementFault::NegativeZeroProduct => input.first_beta_product = -0.0,
        ElementFault::UnadvancedProduct => input.first_beta_product = 1.0,
        ElementFault::ParameterOverflow => input.first_moment = f32::MAX,
    }
    // When: the complete law validates inputs/domains, then each produced moment and parameter.
    let observed = apply_adamw(&fixture.configuration, &fixture.plan.descriptor(0)?, input);
    // Then: a finite parameter cannot hide an overflowing second moment, or conversely.
    assert_eq!(observed.err(), Some(expected));
    Ok(())
}

#[test]
fn should_refuse_a_decay_only_update_when_imported_second_moment_correction_overflows()
-> Result<(), Box<dyn Error>> {
    // Given: finite imported moments and age-one beta products with an overflowing correction.
    let fixture = StepFixture::adamw32(0.5)?;
    let input = AdamWElementInput {
        master_parameter: 1.0,
        gradient: 0.5,
        first_moment: 1.0e30,
        second_moment: f32::MAX,
        first_beta_product: fixture.configuration.beta_one(),
        second_beta_product: fixture.configuration.beta_two(),
    };
    // When: bias correction reaches infinity although all three published outputs could be finite.
    let observed = apply_adamw(&fixture.configuration, &fixture.plan.descriptor(0)?, input);
    // Then: denominator safety refuses instead of silently dropping the adaptive update.
    assert_eq!(
        observed.err(),
        Some(OptimizerStepError::NonFinite("corrected second moment"))
    );
    Ok(())
}
