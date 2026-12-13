//! Real public library owners exercise runner lifecycle failure, without a fake numerical callback.

use super::*;
use crate::engine::Parameters;
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, WorkloadConfiguration, serialize_configuration,
};
use std::error::Error;

fn owner(input_width: i32) -> Result<ResidentPredictionOwner, Box<dyn Error>> {
    let model =
        kamerton_configuration::test_support::model_configuration(input_width, 2, 3, 1, 2, true)?;
    let record = ConfigurationRecord::new(
        model,
        None,
        crate::engine::offered_executions()?[0].clone(),
        Some(WorkloadConfiguration::new(2, None)?),
    );
    let bytes = serialize_configuration(&record)?;
    let configuration = AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &kamerton_cryptography::sha256_hex(&bytes),
    )?;
    Ok(ResidentPredictionOwner::new(
        crate::runner::compose_engine(Parameters::initialize(model, 7)?, configuration, 1)?,
    )?)
}

fn prepared(foreign_second: bool) -> Result<PreparedForward, Box<dyn Error>> {
    let owner = owner(2)?;
    let first = owner.bind_input(vec![0.25, -0.5, 0.75, 1.0], 2)?;
    let second = if foreign_second {
        owner_with_foreign_shape()?
    } else {
        owner.bind_input(vec![-0.5, 0.75, 1.0, -0.25], 2)?
    };
    let output = owner.allocate_output()?;
    Ok(PreparedForward {
        owner,
        batches: vec![first, second],
        output,
        tracker: forward_sequence::ForwardPrefixTracker::new(
            forward_sequence::ForwardWork::decode(
                br#"{"forward_count":2,"schema":"kamerton.forward-sequence-control/v1"}"#,
                2,
                SessionWorkMode::Exact,
            )
            .map_err(OperationFailure::usage)?,
        ),
    })
}

fn owner_with_foreign_shape() -> Result<PreparedPredictionInput, Box<dyn Error>> {
    Ok(owner(3)?.bind_input(vec![0.25; 6], 2)?)
}

#[test]
fn should_poison_lifecycle_when_real_owner_refuses_after_partial_completion()
-> Result<(), Box<dyn Error>> {
    // Given: one valid input followed by a separately valid but foreign-shape bound input.
    let mut prepared = prepared(true)?;
    // When: the actual resident owner completes one projection graph then refuses the next.
    assert!(prepared.run(2).is_err());
    // Then: partial private progress does not become a successful request prefix or retry.
    assert_eq!(prepared.owner.completed_forward_count(), 1);
    assert_eq!(prepared.tracker.completed(), 0);
    assert!(prepared.run(1).is_err());
    assert!(prepared.finish().is_err());
    Ok(())
}

#[test]
fn should_refuse_early_finish_and_allow_only_complete_actual_prefix() -> Result<(), Box<dyn Error>>
{
    // Given: one immutable two-input request total.
    let mut early = prepared(false)?;
    assert_eq!(early.run(1)?, 1);
    // When: finalization is requested before all originally admitted work completes.
    let early_result = early.finish();
    // Then: early finalization is refused; a distinct complete owner publishes normally.
    assert!(early_result.is_err());
    let mut complete = prepared(false)?;
    assert_eq!(complete.run(1)?, 1);
    assert_eq!(complete.run(1)?, 2);
    assert!(complete.finish().is_ok());
    Ok(())
}
